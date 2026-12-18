# Results

Every number on this page comes from the files in [`results/`](../results). Models are trained on ALL-IDB and tested
without fine-tuning on the 10,661 cells of C-NMC 2019 (7,272 ALL, 3,389 HEM). Values are mean ± sample standard
deviation over the seeds 42, 123 and 2025. Predictions use the default threshold of 0.5. Macro-F1 is the primary metric.

## 1. Main comparison

No test-time normalization, no test-time augmentation. This is Table III of the paper, plus the FocusAugMix model without
stain augmentation, which is in the same result files.

| Model | Macro-F1 | Accuracy | Recall (abnormal) | Recall (normal) | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| CoAtNet-0 (baseline) | 0.4185&nbsp;±&nbsp;0.022 | 0.659 | 95.1 % | 3.2 % | 0.341 |
| ConvNeXt V2 (no mix) | 0.5636&nbsp;±&nbsp;0.082 | 0.634 | 68.4 % | 52.5 % | 0.366 |
| ConvNeXt V2 + FocusAugMix, no stain augmentation | 0.3486&nbsp;±&nbsp;0.141 | 0.392 | 13.3 % | 94.7 % | 0.609 |
| ConvNeXt V2 + FocusAugMix + stain augmentation (proposed) | 0.5535&nbsp;±&nbsp;0.119 | 0.570 | 48.4 % | 75.5 % | 0.430 |

The gap is the in-domain validation accuracy (1.000 in every run) minus the external accuracy.

![Confusion matrices on C-NMC for CoAtNet-0, ConvNeXt V2 without mixing and the proposed configuration](../figures/cm_no_norm_3models.png)

The matrices are the mean over the three seeds. The panel titled "FocusAugMix (Ours)" is the proposed configuration,
which is trained with stain augmentation, and "no_mix" is the ConvNeXt V2 without mixing.

How to read the table:

- **Accuracy hides the failure of the baseline.** About 68 % of the C-NMC cells are ALL, so CoAtNet-0 reaches an accuracy
  of 0.659 by calling almost every cell abnormal. Its recall of normal cells is 3.2 %.
- **The proposed configuration and the no-mix model are tied on macro-F1** (0.5535 and 0.5636, paired t-test p = 0.899).
  They make different errors. The proposed one finds fewer abnormal cells (48.4 % against 68.4 %) and more normal cells
  (75.5 % against 52.5 %). For screening, a missed malignant cell is the costly error, so this balance is not an
  improvement by itself.
- **FocusAugMix without stain augmentation is the weakest ConvNeXt V2 variant**, and its macro-F1 ranges from 0.245 to
  0.509 across seeds.
- **Seed variance is large.** The proposed configuration ranges from 0.4327 to 0.6703 across the three seeds.

## 2. Per-seed macro-F1

| Model | Seed 42 | Seed 123 | Seed 2025 | Mean&nbsp;±&nbsp;std |
| --- | ---: | ---: | ---: | ---: |
| CoAtNet-0 (baseline) | 0.4051 | 0.4443 | 0.4061 | 0.4185&nbsp;±&nbsp;0.0223 |
| ConvNeXt V2 (no mix) | 0.4954 | 0.5411 | 0.6542 | 0.5636&nbsp;±&nbsp;0.0817 |
| ConvNeXt V2 + FocusAugMix, no stain augmentation | 0.5086 | 0.2452 | 0.2920 | 0.3486&nbsp;±&nbsp;0.1405 |
| ConvNeXt V2 + FocusAugMix + stain augmentation (proposed) | 0.4327 | 0.6703 | 0.5576 | 0.5535&nbsp;±&nbsp;0.1189 |

## 3. Test-time normalization

Macro-F1 when the C-NMC images are normalized before inference. The reference is fitted on ALL-IDB training images
(see [METHODS.md](METHODS.md)).

| Model | No normalization | Macenko | Reinhard |
| --- | ---: | ---: | ---: |
| CoAtNet-0 (baseline) | 0.4185&nbsp;±&nbsp;0.022 | 0.3762&nbsp;±&nbsp;0.068 | 0.4063&nbsp;±&nbsp;0.000 |
| ConvNeXt V2 (no mix) | 0.5636&nbsp;±&nbsp;0.082 | 0.4416&nbsp;±&nbsp;0.028 | 0.4710&nbsp;±&nbsp;0.056 |
| ConvNeXt V2 + FocusAugMix, no stain augmentation | 0.3486&nbsp;±&nbsp;0.141 | 0.4142&nbsp;±&nbsp;0.080 | 0.4652&nbsp;±&nbsp;0.164 |
| ConvNeXt V2 + FocusAugMix + stain augmentation (proposed) | 0.5535&nbsp;±&nbsp;0.119 | 0.4364&nbsp;±&nbsp;0.022 | 0.5187&nbsp;±&nbsp;0.050 |

Normalization lowers macro-F1 for three of the four models and raises it for the FocusAugMix model without stain
augmentation, whose standard deviations are large. **This comparison is confounded**: the released C-NMC images were
already stain-normalized by the dataset providers, so the test-time normalizers re-normalize normalized images. It
cannot show whether robustness comes from training or from normalization.

![Mean confusion matrices of the proposed configuration on C-NMC without normalization, with Macenko and with Reinhard normalization](../figures/cm_focusmix_stain_conditions.png)

## 4. Test-time augmentation

Eight views (flips and rotations) averaged at inference, no normalization:

| Model | No TTA | 8 views | Change |
| --- | ---: | ---: | ---: |
| CoAtNet-0 (baseline) | 0.4185 | 0.4147 | -0.0038 |
| ConvNeXt V2 (no mix) | 0.5636 | 0.5670 | +0.0034 |
| ConvNeXt V2 + FocusAugMix, no stain augmentation | 0.3486 | 0.3399 | -0.0087 |
| ConvNeXt V2 + FocusAugMix + stain augmentation (proposed) | 0.5535 | 0.5578 | +0.0043 |

The changes are small compared with the spread between seeds, so the headline numbers use no TTA.

## 5. Statistical tests

Paired tests on the per-seed macro-F1 of Section 2. With three seeds the tests have little power; read the effect sizes
as indications only.

| Comparison (a vs b) | Mean difference (a − b) | Cohen's d | Paired t-test p | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| Proposed vs CoAtNet-0 | +0.1350 | 1.35 | 0.145 | 0.250 |
| ConvNeXt V2 (no mix) vs CoAtNet-0 | +0.1451 | 1.63 | 0.106 | 0.250 |
| Proposed vs ConvNeXt V2 (no mix) | -0.0101 | -0.08 | 0.899 | 1.000 |
| Proposed vs FocusAugMix without stain augmentation | +0.2049 | 0.80 | 0.300 | 0.500 |

With n = 3 the smallest possible two-sided Wilcoxon p-value is 0.25. The full output is in
[`results/comparison/significance.md`](../results/comparison/significance.md).

## 6. Model size

| Model | Parameters | FLOPs | GMACs | Latency, batch 1 | Latency, batch 32 | Throughput, batch 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt V2-Tiny | 27.9 M | 8.91 G | 4.45 | 13.80 ms/img | 5.17 ms/img | 193 img/s |
| CoAtNet-0 | 26.7 M | 8.81 G | 4.41 | 15.89 ms/img | 4.30 ms/img | 233 img/s |

Input 224 × 224, FP32, an NVIDIA GeForce RTX 3050 Laptop GPU. Latency depends on the hardware; compare the two rows with
each other, not with other machines. The capacity of the two models is matched.

## 7. Single-seed ablation

One run per configuration with seed 42, macro-F1 on C-NMC without normalization. **Do not compare these values with the
three-seed means above.** The proposed configuration has a macro-F1 of 0.635 in this table and 0.433 in the three-seed
comparison with the same seed. Training is not bit-reproducible, which is the likely reason. Differences of the size seen
here are within run-to-run variation, so the table is indicative only.

| Experiment | Configuration | Macro-F1 | Accuracy | Recall (abnormal) | Recall (normal) |
| --- | --- | ---: | ---: | ---: | ---: |
| `no_mix` | No mixing | 0.540 | 0.668 | 87.7 % | 22.0 % |
| `saliency` | SaliencyMix patch | 0.546 | 0.709 | 95.8 % | 17.4 % |
| `focusmix` | FocusAugMix | 0.424 | 0.438 | 20.6 % | 93.4 % |
| `focusmix_stain` | FocusAugMix + stain, σ_mean 0.15 | 0.635 | 0.658 | 66.7 % | 64.0 % |
| `focusmix_stain_strong` | FocusAugMix + stain, σ_mean 0.25 | 0.413 | 0.427 | 20.3 % | 90.7 % |
| `focusmix_stain_max` | FocusAugMix + stain, σ_mean 0.35 | 0.506 | 0.508 | 32.5 % | 90.1 % |
| `no_mix_mha` | No mixing + attention | 0.266 | 0.331 | 2.4 % | 99.0 % |
| `focusmix_mha` | FocusAugMix + attention | 0.338 | 0.375 | 10.1 % | 96.1 % |
| `focusmix_mha_strong` | FocusAugMix, paste ratio 0.30 + attention | 0.434 | 0.437 | 27.0 % | 79.4 % |
| `focusmix_cam` | FocusAugMix with Grad-CAM + attention | 0.433 | 0.441 | 23.5 % | 88.4 % |

The most consistent signal is that the four variants with a multi-head attention block (0.27 to 0.43) score below
`no_mix`, `saliency` and the stain-augmented configuration. The choice of σ_mean = 0.15 was not checked across seeds.

## 8. Threshold calibration (diagnostic)

Each result file also has `*_calibrated` entries. They use the threshold on the probability of the normal class that
maximizes macro-F1 on the C-NMC labels, so they are optimistic and are not part of the paper's headline numbers. They do
show how much the operating point matters: for the three-seed run of `focusmix_stain` with seed 42, the macro-F1 rises
from 0.433 at the threshold 0.5 to 0.628 at 0.70.

## 9. Limitations

- Each site is one dataset, so site, cohort, acquisition and stain pipeline cannot be separated.
- The specimen type of C-NMC is described inconsistently by its providers, and its images are stain-normalized
  already. The results do not support a claim about robustness to stain or specimen.
- In-domain validation is saturated (macro-F1 1.000 on 204 crops) and does not discriminate between models.
- Only the three-model comparison uses several seeds. The whole ablation of Section 7 is single-seed. Its one consistent
  signal, that all four attention variants score below `no_mix`, `saliency` and the proposed configuration, comes from
  four different configurations and not from repeated seeds.
- Metrics use a fixed threshold of 0.5. Threshold-independent metrics and an operating-point analysis are not included.
- The CoAtNet-0 baseline was not trained with the stain augmentation, so the comparison cannot show that the effect is
  independent of the architecture.
- Absolute macro-F1 is moderate (about 0.55) and abnormal recall is 48.4 %. **The model is not a medical device and is not
  suited for clinical use.**

## 10. Result files

| Folder | Content |
| --- | --- |
| `results/multiseed/` | `focusmix_stain`, `no_mix`, `focusmix` with seeds 42, 123, 2025: per-seed JSON, `manifest.json`, `aggregate.json`, `aggregate.md` |
| `results/coatnet/` | the same for `coatnet_0` |
| `results/multiseed_tta8/`, `results/coatnet_tta8/` | the same models evaluated with eight-view TTA |
| `results/comparison/` | `aggregate.json` of the four models, `significance.md`, `complexity.md` |
| `results/ablation/summary.json` | the single-seed runs of Section 7, one entry per experiment (the per-experiment files that `evaluate_external.py` also writes are not kept) |
| `figures/` | confusion matrices as PNG and PDF |

Each per-seed JSON file holds the confusion matrix and the metrics of the validation pass and of the three C-NMC
conditions (`in_domain_val`, `cnmc_no_norm`, `cnmc_macenko`, `cnmc_reinhard`), the calibrated variants, the
`domain_shift_gap`, the TTA setting, the seed and the path of the evaluated checkpoint on the original machine.

## 11. Differences from the paper

The numbers in this repository come from the code in `src/` as released here, and the result files are the record of what
was run. In the points below, the code or the data differ from the way the paper describes them.

| Topic | Paper | Code and data | Details |
| --- | --- | --- | --- |
| ALL-IDB crops | About 760 crops, split 556 / 204 (Section II-A, Table I) | 826 training and 204 validation crops, 1,030 in total. The validation count agrees | [METHODS 1.1](METHODS.md#11-training-and-validation-all-idb-italy) |
| FocusAugMix | Content of x_b is pasted into the low-saliency superpixels of x_a, which preserves its salient regions (Section II-D, Fig. 2) | SLIC runs on x_a and the saliency map on x_b. The superpixels with the highest mean saliency of x_b are replaced by the pixels of x_b | [METHODS 3.4](METHODS.md#34-focusaugmix) |
| Attention block | Inserted before the head (Section II-C) | In the `_mha` experiments and `focusmix_cam` it follows backbone stage 2 (384 channels, 14 × 14), and the last stage comes after it. The headline models have no attention block | [METHODS 2](METHODS.md#2-models) |
| Stain augmentation | ReinhardJitter is added to FocusAugMix (Section II-D). The geometric augmentation is not described | The `focusmix_stain*` experiments also use rotation up to 180° instead of 20° and a random perspective transform, so `focusmix` against `focusmix_stain` changes more than the stain jitter | [METHODS 3.2](METHODS.md#32-robust-pipeline-use_robust_augtrue) |
| Training length | 30 epochs, best checkpoint by validation macro-F1 (Section II-H, Table II). Early stopping is not mentioned | Early stopping on the validation loss with patience 10. Validation macro-F1 reaches 1.000 within a few epochs and a tie does not replace the saved checkpoint, so the evaluated checkpoints come from epoch index 1 to 12 | [METHODS 4](METHODS.md#4-loss-and-optimization) |

Section 7 also notes that the proposed configuration with seed 42 scores 0.635 in the single-seed ablation and 0.433 in
the three-seed comparison.