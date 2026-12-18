# Methods

This page describes what the code in `src/` does, step by step, with the file that implements each step. Settings that
are not listed are library defaults. Section 7 lists every experiment name that `main.py` accepts.

The task is binary classification of single white blood cell crops into **Abnormal** (a lymphoblast of acute
lymphoblastic leukemia, ALL) and **Normal**. Class indices follow alphabetical order, `Abnormal = 0` and `Normal = 1`,
so confusion matrices in the result files have the true class in the rows and `[Abnormal, Normal]` in both axes.

## 1. Data

### 1.1 Training and validation: ALL-IDB (Italy)

[ALL-IDB](https://scotti.di.unimi.it/all/) has two subsets. ALL-IDB1 has 108 full-field smear images
(2592 × 1944) with the centroids of the blast cells in `.xyc` files. ALL-IDB2 has 260 cell images of 257 × 257 pixels.
`src/segment_dataset.py` turns both into a folder of 257 × 257 crops:

- ALL-IDB1 images labelled abnormal: one crop around every annotated blast centroid.
- ALL-IDB1 images labelled normal: they have no annotations, so white blood cells are found with a fixed detector. It
  thresholds the image in HSV (lower bound `[110, 30, 20]`, upper bound `[175, 255, 160]`), closes and opens the mask
  with elliptical kernels, keeps contours with an area of 1,000 to 35,000 pixels and a circularity of at least 0.35, then
  keeps the largest cells that are at least 200 pixels apart, at most 20 per image.
- ALL-IDB2 images: used as they are.
- Crops are saved as JPEG with quality 95.

Each subset is split into training and validation at the image level, 80 % to 20 %, with `random.seed(42)`. The split
is done separately for ALL-IDB1 and ALL-IDB2. Running the script on the original data gives:

| | Source images | Train crops | Validation crops |
| --- | ---: | ---: | ---: |
| ALL-IDB1 | 108 | 618 | 152 |
| ALL-IDB2 | 260 | 208 | 52 |
| **Total** | 368 | **826** (529 Abnormal, 297 Normal) | **204** (111 Abnormal, 93 Normal) |

The ALL-IDB page describes ALL-IDB2 as cropped areas of interest of the ALL-IDB1 images. Because the two subsets are
split independently, a cell can appear in the training part of one subset and the validation part of the other. This
was not checked. It can only affect the in-domain validation score, which is saturated anyway (Section 6), and it cannot
affect the external test.

### 1.2 External test: C-NMC 2019 (India)

The external test set is the labelled training release of [C-NMC 2019](https://doi.org/10.7937/tcia.2019.dc64i46r)
with 10,661 single-cell images: 7,272 ALL and 3,389 HEM (normal). Its three folds are merged into one folder with the
sub-folders `all/` and `hem/` (see [REPRODUCING.md](REPRODUCING.md)). The images are never used for training,
checkpoint selection or fitting a normalizer. The only use of their labels besides scoring is the diagnostic threshold
calibration in Section 5.

Two properties of the set limit what the results can show:

- The released images were already stain-normalized by the dataset providers (GCTI-SN).
- Its documentation and publications describe the specimen differently (blood smear versus bone marrow aspirate).

For these reasons the study calls the shift a cross-site shift, and it does not claim a controlled stain shift or
specimen shift.

All images are resized to 224 × 224 and normalized with the ImageNet mean and standard deviation.

## 2. Models

| | ConvNeXt V2-Tiny | CoAtNet-0 |
| --- | --- | --- |
| timm name | `convnextv2_tiny.fcmae_ft_in22k_in1k` | `coatnet_0_rw_224.sw_in1k` |
| Pre-training | FCMAE, then ImageNet-22k and ImageNet-1k fine-tuning | ImageNet-1k |
| Head | global average pool, dropout 0.3, linear to 2 logits | the same |
| Parameters | 27.9 M | 26.7 M |
| FLOPs at 224 × 224 | 8.91 G | 8.81 G |

FLOPs are counted with `torch.utils.flop_counter` (one multiply-add counts as two FLOPs). The classes are
`ConvNeXtV2Classifier` and `CoAtNetClassifier` in `src/lightning_model.py`.

**Optional multi-head attention (ablation only).** The experiments with `_mha` in their name, and `focusmix_cam`, add one
`nn.MultiheadAttention` block (8 heads, dropout 0.1) with a residual connection and layer norm. It is applied to the
384-channel feature map (14 × 14 = 196 tokens) that leaves backbone stage index 2, and the last stage follows it. The
models of the headline comparison have no attention block.

## 3. Training-time augmentation

All augmentations are in `src/data_module.py`.

### 3.1 Standard pipeline

Resize to 224 × 224, horizontal flip, vertical flip, rotation up to 20°, color jitter (brightness, contrast and
saturation 0.25, hue 0.08), grayscale with probability 0.05, Gaussian blur (kernel 3, sigma 0.1 to 1.5) with probability
0.2, tensor conversion and ImageNet normalization.

### 3.2 Robust pipeline (`use_robust_aug=True`)

Every `focusmix_stain*` experiment uses this pipeline. It differs from the standard one in three ways:

- rotation up to **180°** instead of 20°;
- a random perspective transform (distortion 0.1, probability 0.3);
- **ReinhardJitter** with probability `stain_aug_prob`, applied after the color jitter.

So the comparison between `focusmix` and `focusmix_stain` changes the geometric augmentation as well as the stain
augmentation.

### 3.3 ReinhardJitter

For each LAB channel, with the channel mean μ and standard deviation σ of the image itself, the channel is standardized
and re-scaled with a perturbed mean and standard deviation:

```
μ' = μ + N(0, σ_mean · σ)        σ' = σ · exp(N(0, σ_std))
```

The settings are `σ_mean = 0.15`, `σ_std = 0.10` and a probability of 0.5 for the headline model.
`focusmix_stain_strong` uses 0.25, 0.15 and 0.7, and `focusmix_stain_max` uses 0.35, 0.20 and 0.8.

### 3.4 FocusAugMix

With probability `aug_prob = 0.5` a training crop A is mixed with a partner B before the pipeline above is applied
(the mixing works on the 257 × 257 crop). B is drawn uniformly from the other training images, whatever its class.

1. SLIC superpixels are computed on A (`n_segments = 50`, `compactness = 10`).
2. A spectral-residual saliency map is computed on B. For each superpixel of A, the score is the mean of B's saliency
   inside it.
3. The superpixels are sorted by this score, highest first. The first `int(0.25 · n)` of them (`n` is the number of
   superpixels SLIC returned, at least one superpixel is always used) are replaced by the pixels of B at the same
   positions.
4. The mixing coefficient is `λ = 1 − (pasted area / image area)`.

The saliency map is the spectral residual of the gray image, scaled to [0, 1]. With `F` the 2-D Fourier transform of the
image, `A = log(|F| + 1e-8)` and `φ` the phase of `F`, the residual is `R = A − box_blur_3x3(A)`. The map is
`|IFFT(exp(R + iφ))|²`, smoothed with a Gaussian (9 × 9 kernel, σ = 2.5) and min–max scaled. The superpixels come from
`skimage.segmentation.slic` on the RGB crop with the two arguments above, `start_label = 0` and `channel_axis = 2`; every
other argument keeps its default.

The loss of the mixed image is `λ · FL(ŷ, y_A) + (1 − λ) · FL(ŷ, y_B)`.

In `focusmix_cam` the score of step 2 is `0.6 · saliency(B) + 0.4 · GradCAM(A)`. The Grad-CAM map belongs to the base
image A, not to B. It is taken from the output of the last backbone stage (`backbone.stages[3]`) for the class that the
model currently predicts, in evaluation mode and with the validation transform. The channel weights are the spatial mean
of the gradients, the map is `ReLU(Σ_c w_c · activation_c)`, resized bilinearly to the input size and min–max scaled per
image. The maps of all training images are regenerated at the start of epochs 0, 5, 10 and so on (`GradCAMRefresher` in
`src/main.py`).

### 3.5 SaliencyMix variant

`saliency` pastes one square patch of B into A. The patch is centered on the saliency peak of B, and its area is 25 % of
the image.

### 3.6 CutMix and Mixup (CoAtNet-0 baseline)

The baseline has no dataset-level mixing. Each batch is mixed with probability 0.5. Half of the mixed batches use
CutMix (λ from Beta(1, 1)), the other half Mixup (λ from Beta(0.2, 0.2)).

## 4. Loss and optimization

| Setting | Value |
| --- | --- |
| Loss | class-weighted focal loss, `(1 − p_t)^γ` times the weighted cross-entropy, γ = 2 |
| Class weights | `N / (K · n_k)` from the training set: 0.7807 (Abnormal), 1.3906 (Normal) |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.05 (applied to all parameters) |
| Layer-wise decay (ConvNeXt V2) | 0.75 per stage |
| Learning-rate schedule | linear warm-up for 3 epochs (5 for the `_mha` experiments), then cosine decay to 0 at epoch 30; stepped once per epoch |
| Epochs, batch size | at most 30, 32 |
| Precision, gradient clipping | bf16 mixed, 1.0 |
| Early stopping | validation loss, patience 10 |
| Checkpoint | best validation macro-F1, one checkpoint kept (plus `last.ckpt`) |

The layer-wise multipliers on the base learning rate are 1.0 for the head, 0.75, 0.5625, 0.4219 and 0.3164 for backbone
stages 3 to 0, and 0.2373 for the stem. CoAtNet-0 uses one learning rate for all parameters.

Validation macro-F1 reaches 1.0 within a few epochs in all multi-seed runs and in nine of the ten single-seed runs
(`focusmix_cam` peaks at 0.990). A later epoch with the same score does not replace the saved checkpoint, so the
evaluated checkpoint is the first epoch that reaches the maximum. In the committed runs this is epoch index 1 to 12 (the
index in `epoch=07-val_f1=1.0000.ckpt` starts at 0).

Training is not bit-reproducible: the trainer runs with `deterministic=False`, and `cudnn.benchmark` is on.

## 5. Evaluation

`src/evaluate_external.py` evaluates one checkpoint under these conditions:

| Key in the result file | Condition |
| --- | --- |
| `in_domain_val` | ALL-IDB validation crops |
| `cnmc_no_norm` | C-NMC 2019, no normalization (**the headline condition**) |
| `cnmc_macenko` | C-NMC 2019 after Macenko stain normalization |
| `cnmc_reinhard` | C-NMC 2019 after Reinhard color transfer |
| `*_calibrated` | the same predictions with a threshold chosen on the C-NMC labels |

- **Test-time normalizers.** The reference statistics come from 100 ALL-IDB training images, 50 per class, drawn with
  seed 42. Macenko is fitted on the single image whose LAB mean is closest to the mean of these 100 images. Reinhard
  uses the average LAB mean and standard deviation of the 100 images. If a normalizer fails on an image, the raw image
  is used and a warning is printed.
- **Test-time augmentation.** `--tta-n 8` averages the softmax over the eight views of the dihedral group (identity,
  two flips, three rotations and two flipped rotations). The headline setting is no TTA.
- **Threshold calibration.** The `*_calibrated` entries use the threshold on the probability of the normal class
  (0.05 to 0.95 in steps of 0.01) that maximizes macro-F1 of the `cnmc_no_norm` condition on the C-NMC labels. This uses
  the test labels, so the numbers are optimistic and only diagnostic. The paper reports metrics at the default 0.5
  threshold.
- **Metrics.** Macro-F1 is the main metric because 68 % of the C-NMC cells are ALL. Per-class recall is computed from the
  confusion matrix. `domain_shift_gap` is the in-domain validation accuracy minus the external accuracy.

Across seeds, `src/aggregate_seeds.py` reports the mean and the sample standard deviation (n − 1).
`src/significance_test.py` runs paired t-tests and Wilcoxon signed-rank tests on the per-seed macro-F1 and reports
Cohen's d for paired samples (the mean of the differences divided by their standard deviation). With three seeds the
smallest possible two-sided Wilcoxon p-value is 0.25, so it can never be significant.

## 6. In-domain validation is saturated

All multi-seed runs reach a validation macro-F1 of 1.000 on the 204 validation crops. This number cannot separate the
models, and it says little about performance at another site. The external C-NMC results are the ones to read.

## 7. Experiment registry

`python src/main.py --exp <name>` accepts the names below. The paper's headline comparison uses `focusmix_stain`,
`no_mix` and `coatnet_0` with three seeds; `focusmix` is the third three-seed run. The other names are the single-seed
ablation of the paper (seed 42, see [RESULTS.md](RESULTS.md)).

| Name | Backbone | Mixing | Attention | Robust pipeline and ReinhardJitter | Warm-up epochs |
| --- | --- | --- | --- | --- | ---: |
| `no_mix` | ConvNeXt V2-Tiny | none | no | no | 3 |
| `no_mix_mha` | ConvNeXt V2-Tiny | none | yes | no | 5 |
| `saliency` | ConvNeXt V2-Tiny | SaliencyMix patch | no | no | 3 |
| `focusmix` | ConvNeXt V2-Tiny | FocusAugMix | no | no | 3 |
| `focusmix_mha` | ConvNeXt V2-Tiny | FocusAugMix | yes | no | 5 |
| `focusmix_mha_strong` | ConvNeXt V2-Tiny | FocusAugMix, paste ratio 0.30 | yes | no | 5 |
| `focusmix_cam` | ConvNeXt V2-Tiny | FocusAugMix with Grad-CAM | yes | no | 5 |
| `focusmix_stain` | ConvNeXt V2-Tiny | FocusAugMix | no | yes, σ_mean 0.15 | 3 |
| `focusmix_stain_strong` | ConvNeXt V2-Tiny | FocusAugMix | no | yes, σ_mean 0.25 | 3 |
| `focusmix_stain_max` | ConvNeXt V2-Tiny | FocusAugMix | no | yes, σ_mean 0.35 | 3 |
| `coatnet_0` | CoAtNet-0 | CutMix and Mixup per batch | no | no | 3 |

The CoAtNet-0 configuration with the robust pipeline is not registered and has no result file.