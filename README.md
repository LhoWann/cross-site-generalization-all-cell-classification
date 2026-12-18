<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" width="100%" alt="Mean macro-F1 over three seeds on C-NMC 2019 for three models trained on ALL-IDB: CoAtNet-0 0.4185, ConvNeXt V2 without mixing 0.5636, ConvNeXt V2 with FocusAugMix and stain augmentation 0.5535. All three score 1.000 on the ALL-IDB validation split.">
  </picture>
</p>

# Improving Cross-Site Generalization of ALL Cell Classification Using ConvNeXt V2 with Train-Time Stain Augmentation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper: IBITeC 2026](https://img.shields.io/badge/paper-IBITeC%202026-blue.svg)](#citation)

Code, result files and figures for the paper of the same name, to appear in the proceedings of the 2026 IEEE
International Biomedical Instrumentation and Technology Conference (IBITeC).

Classifiers for acute lymphoblastic leukemia (ALL) are usually tested on a held-out part of the data they were trained
on. Here, models are trained on one site (ALL-IDB, Italy) and tested without fine-tuning on another (C-NMC 2019,
India). The study asks what a saliency-guided mixing augmentation (FocusAugMix) and a train-time stain augmentation
(ReinhardJitter) change under this shift, and compares a ConvNeXt V2-Tiny with a no-mixing ConvNeXt V2 and a
capacity-matched CoAtNet-0 over three seeds. It is an empirical study with negative results, not a new method.

[Results](#results) · [Quick start](#quick-start) · [Methods](docs/METHODS.md) · [Reproducing](docs/REPRODUCING.md) ·
[Full results](docs/RESULTS.md) · [Citation](#citation)

## Results

- In-domain validation is saturated: every model reaches a macro-F1 of 1.000 on ALL-IDB, so it cannot separate them.
- On 10,661 C-NMC cells, the proposed configuration (ConvNeXt V2-Tiny with FocusAugMix and stain augmentation) reaches a
  macro-F1 of 0.5535 ± 0.119 over three seeds. A ConvNeXt V2 without mixing scores the same within the seed noise
  (0.5636 ± 0.082, paired t-test p = 0.90). The CoAtNet-0 baseline reaches 0.4185 ± 0.022 and recognizes only 3.2 % of
  the normal cells.
- The proposed configuration has balanced recall (48.4 % abnormal, 75.5 % normal), but it gets there by giving up
  abnormal sensitivity, so it is not a ready operating point for screening. In the single-seed ablation, attention blocks
  and a stronger stain jitter did not help, and 8-view test-time augmentation changed macro-F1 by less than 0.01.

| Model | Macro-F1 | Accuracy | Recall (abnormal) | Recall (normal) | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| CoAtNet-0 (baseline) | 0.4185&nbsp;±&nbsp;0.022 | 0.659 | 95.1 % | 3.2 % | 0.341 |
| ConvNeXt V2 (no mix) | 0.5636&nbsp;±&nbsp;0.082 | 0.634 | 68.4 % | 52.5 % | 0.366 |
| ConvNeXt V2 + FocusAugMix + stain augmentation (proposed) | 0.5535&nbsp;±&nbsp;0.119 | 0.570 | 48.4 % | 75.5 % | 0.430 |

Mean ± standard deviation over seeds 42, 123 and 2025, on C-NMC 2019 without test-time normalization or augmentation.
Gap is the in-domain validation accuracy (1.000) minus the C-NMC accuracy. The same runs also include FocusAugMix without
stain augmentation, the weakest ConvNeXt V2 variant (0.3486&nbsp;±&nbsp;0.141). It is not in Table III of the paper; see
[docs/RESULTS.md](docs/RESULTS.md#1-main-comparison).

![Confusion matrices on C-NMC](figures/cm_no_norm_3models.png)

The matrices are the mean over the three seeds. The panel titled "FocusAugMix (Ours)" is the proposed configuration,
which is trained with stain augmentation.

Per-seed values, the tests of significance, test-time normalization, TTA, model size and the single-seed ablation are in
[docs/RESULTS.md](docs/RESULTS.md). The same page lists
[where the code differs from the paper's description](docs/RESULTS.md#11-differences-from-the-paper).

## Quick start

```bash
git clone https://github.com/LhoWann/cross-site-generalization-all-cell-classification.git
cd cross-site-generalization-all-cell-classification
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest
```

`pytest` needs no data, GPU or internet connection and takes about a minute on a laptop CPU. It checks that the
committed result files give the numbers above, that the aggregation and significance scripts rebuild them, and that the
models, augmentations and command-line scripts work. If a newer package release breaks something, install
`requirements-tested.txt` instead of `requirements.txt`.

To run the whole pipeline you need ALL-IDB and C-NMC 2019 (neither is included) and a CUDA GPU. All commands run from
the repository root; [docs/REPRODUCING.md](docs/REPRODUCING.md) explains where to get the data and how to arrange it.

```bash
python src/segment_dataset.py                                                # ALL-IDB -> dataset/
python src/run_multiseed.py --cnmc-dir "PKG_C_NMC 2019/C-NMC_train_merged"   # train and evaluate, 3 variants x 3 seeds
python src/aggregate_seeds.py                                                # mean and std over seeds
python src/significance_test.py                                              # paired tests
python src/plot_confusion_matrices.py                                        # figures/
```

These commands train the three ConvNeXt V2 variants. The CoAtNet-0 baseline and the eight-view TTA runs need extra
options, which [section 5 of docs/REPRODUCING.md](docs/REPRODUCING.md#5-train-and-evaluate) lists.

```mermaid
flowchart LR
    A["ALL-IDB1 + ALL-IDB2"] -->|segment_dataset.py| B["dataset/ crops"]
    B -->|main.py or run_multiseed.py| C["checkpoints/"]
    C -->|evaluate_external.py| D["per-seed JSON files"]
    E["C-NMC 2019 (merged folds)"] --> D
    D -->|aggregate_seeds.py| F["aggregate.json and .md"]
    D -->|significance_test.py| G["significance.md"]
    D -->|plot_confusion_matrices.py| H["figures/"]
```

## Repository layout

```
├── src/                         research code, run as scripts from the repository root
│   ├── segment_dataset.py       ALL-IDB images to 257 x 257 cell crops, image-level 80/20 split
│   ├── data_module.py           data module, FocusAugMix, SaliencyMix, ReinhardJitter
│   ├── lightning_model.py       ConvNeXt V2 and CoAtNet-0 classifiers, focal loss, layer-wise learning-rate decay
│   ├── main.py                  experiment registry and training
│   ├── run_multiseed.py         train and evaluate several seeds
│   ├── evaluate_external.py     evaluation on C-NMC: normalizers, TTA, calibrated thresholds
│   ├── stain_normalize.py       Macenko and Reinhard normalizers
│   ├── aggregate_seeds.py       mean and standard deviation over seeds
│   ├── significance_test.py     paired t-test, Wilcoxon test, Cohen's d
│   ├── complexity_benchmark.py  parameters, FLOPs and latency
│   └── plot_confusion_matrices.py
├── results/                     per-seed JSON files and aggregated tables behind every reported number
├── figures/                     confusion matrices (PNG and PDF)
├── assets/                      README banner and social preview, drawn from results/ by make_banner.py
├── docs/                        METHODS.md, REPRODUCING.md, RESULTS.md
├── tests/                       pytest suite
├── .github/                     CI workflow, issue form and pull request template
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml               ruff and pytest settings
├── requirements.txt             lower bounds of the dependencies
└── requirements-tested.txt      exact versions on which the tests passed
```

## Scope

- **Included:** the code, the per-seed and aggregated results, the figures, and the tests.
- **Not included:** the datasets, which have their own terms, and the trained weights, which are not released. Each
  checkpoint is about 112 MB; every number can be traced to a file in `results/`, and the models can be trained again
  with the commands above.
- **Reproducibility:** training is not bit-reproducible, and macro-F1 on C-NMC varies strongly between runs, so a new
  training run will not match the committed numbers exactly. See [docs/REPRODUCING.md](docs/REPRODUCING.md).
- **Clinical use:** this is research code. It is not a medical device, it has not been clinically validated, and it must
  not be used for diagnosis.

## Citation

If you use this code or the result files, please cite the paper. Page numbers and the DOI will be added when the
proceedings are published. GitHub reads [CITATION.cff](CITATION.cff) for the "Cite this repository" button.

```bibtex
@inproceedings{rafif2026crosssite,
  title     = {Improving Cross-Site Generalization of {ALL} Cell Classification Using {ConvNeXt V2} with Train-Time Stain Augmentation},
  author    = {Rafif, Sulthan and Pradana, Faisal Zaidan and Ridwan, Muhammad and Muhammad, Khalid and Fikri, Rafif},
  booktitle = {Proceedings of the 2026 IEEE International Biomedical Instrumentation and Technology Conference (IBITeC)},
  year      = {2026},
  note      = {In press}
}
```

## Data and related work

- **ALL-IDB** is not public. Its maintainers send it on request, after a signed application form, under their own
  conditions ([official page](https://scotti.di.unimi.it/all/)). R. D. Labati, V. Piuri and F. Scotti, "ALL-IDB: The acute
  lymphoblastic leukemia image database for image processing," in Proc. IEEE Int. Conf. Image Process. (ICIP), 2011,
  pp. 2045-2048.
- **C-NMC 2019** is hosted by [TCIA](https://doi.org/10.7937/tcia.2019.dc64i46r) under the CC BY 3.0 license and the TCIA
  Data Usage Policy, which asks for this citation: S. Mourya, S. Kant, P. Kumar, A. Gupta and R. Gupta, "ALL Challenge
  dataset of ISBI 2019 (C-NMC 2019) (Version 1) [dataset]," The Cancer Imaging Archive, 2019,
  doi:10.7937/tcia.2019.dc64i46r. See also R. Gupta, S. Gehlot and A. Gupta, "C-NMC: B-lineage acute lymphoblastic
  leukaemia: A blood cancer dataset," Medical Engineering & Physics, vol. 103, art. 103793, 2022.
- **Models and tools:** ConvNeXt V2 (Woo et al., CVPR 2023) and CoAtNet (Dai et al., NeurIPS 2021) through
  [timm](https://github.com/huggingface/pytorch-image-models), and
  [PyTorch Lightning](https://github.com/Lightning-AI/lightning). Training starts from the pretrained timm checkpoints
  `convnextv2_tiny.fcmae_ft_in22k_in1k` (CC BY-NC 4.0, non-commercial) and `coatnet_0_rw_224.sw_in1k` (Apache-2.0),
  which timm downloads from the Hugging Face Hub on first use. FocusAugMix was proposed by Mustaqim et al.,
  "FocusAugMix: A data augmentation method for enhancing acute lymphoblastic leukemia classification," Intelligent
  Systems with Applications, vol. 26, art. 200512, 2025.

## Authors

Sulthan Rafif, Faisal Zaidan Pradana, Muhammad Ridwan, Khalid Muhammad and Rafif Fikri, Data Science Study Program,
Telkom University, Surabaya Campus, Indonesia. For questions about the code, please open an issue.

## License

The code, the result files and the figures are released under the [MIT License](LICENSE). The datasets and the pretrained
checkpoints are not covered by this license; each keeps the terms named above.