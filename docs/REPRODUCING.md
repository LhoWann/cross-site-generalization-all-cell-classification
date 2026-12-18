# Reproducing the results

Run every command from the repository root. Quote paths that contain spaces.

| Goal | What you need | Section |
| --- | --- | --- |
| Check the committed numbers against the paper, regenerate tables and figures | Python environment only | [2](#2-check-the-committed-results) |
| Train and evaluate the models again | both datasets and a CUDA GPU | [3](#3-data) to [6](#6-aggregate-test-and-plot) |

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

This repository was checked on Python 3.11 with the newest releases of the packages in `requirements.txt` at the time of
writing: PyTorch 2.16, torchvision 0.29, Lightning 2.6, timm 1.0, NumPy 2.4, SciPy 1.17, scikit-learn 1.9,
scikit-image 0.26, OpenCV 5.1, Pillow 13 and Matplotlib 3.11. `requirements-tested.txt` pins the exact versions of that
check; install it instead if a newer release breaks something. The environment of the paper's training runs was not
recorded; the only version stored in its checkpoints is PyTorch Lightning 2.6.4.

Training uses bf16 mixed precision on `accelerator="auto"`, so a CUDA GPU with bfloat16 support is the intended setup.
Evaluation also works on a CPU. Both stages create the backbone with ImageNet weights first, so the first run needs
internet access to download them from the Hugging Face Hub (the trained weights replace them afterwards).

## 2. Check the committed results

No data or GPU is needed.

```bash
pip install pytest
pytest
```

The tests check, among other things, that the committed `results/*/aggregate.json` files give the numbers of the paper's
Table III, that `aggregate_seeds.py` rebuilds those files from the per-seed JSON files, that the significance tests give
the reported effect sizes, and that every script starts.

The summary tables, the figures and the significance test can be rebuilt from the per-seed files:

```bash
python src/aggregate_seeds.py --results-dir results/multiseed
python src/aggregate_seeds.py --results-dir results/coatnet
python src/aggregate_seeds.py --results-dir results/multiseed_tta8
python src/aggregate_seeds.py --results-dir results/coatnet_tta8
python src/aggregate_seeds.py --results-dir results/multiseed results/coatnet --out-dir results/comparison
python src/significance_test.py
python src/plot_confusion_matrices.py
```

`aggregate.json` and `significance.md` come out identical to the committed files. `plot_confusion_matrices.py` rewrites
`figures/`; the pictures can differ in small rendering details between Matplotlib versions.

`python src/complexity_benchmark.py` measures parameters, FLOPs and latency. It overwrites
`results/comparison/complexity.md` with the numbers of the machine it runs on; the committed file was measured on an
NVIDIA GeForce RTX 3050 Laptop GPU.

## 3. Data

Neither dataset is part of this repository. Follow the terms of each dataset.

### 3.1 ALL-IDB (training and validation)

ALL-IDB is available on request: the maintainers ask applicants to email a signed application form and then send access
instructions (see the [official page](https://scotti.di.unimi.it/all/)). Place the files like this:

```
data/
├── ALL_IDB1/
│   ├── im/     Im001_1.jpg ...   (108 images)
│   └── xyc/    Im001_1.xyc ...   (108 annotation files)
└── ALL_IDB2/
    └── img/    Im001_1.tif ...   (260 images)
```

### 3.2 C-NMC 2019 (external test)

Download the C-NMC 2019 data from [TCIA](https://doi.org/10.7937/tcia.2019.dc64i46r). The labelled training data comes in
three folds, `C-NMC_training_data/fold_0`, `fold_1` and `fold_2`, each with an `all/` and a `hem/` folder of `.bmp`
images. The code expects one folder with `all/` and `hem/` inside, so merge the folds. File names are unique across
the folds, so nothing is overwritten:

```bash
mkdir -p "PKG_C_NMC 2019/C-NMC_train_merged/all" "PKG_C_NMC 2019/C-NMC_train_merged/hem"
cp "PKG_C_NMC 2019"/C-NMC_training_data/fold_*/all/* "PKG_C_NMC 2019/C-NMC_train_merged/all/"
cp "PKG_C_NMC 2019"/C-NMC_training_data/fold_*/hem/* "PKG_C_NMC 2019/C-NMC_train_merged/hem/"
```

The merged folder must hold 7,272 images in `all/` and 3,389 in `hem/`. If you use another location, pass it with
`--cnmc-dir`; the default of `run_multiseed.py` is `PKG_C_NMC 2019/C-NMC_train_merged`.

## 4. Build the ALL-IDB crops

```bash
python src/segment_dataset.py
```

This reads `data/` and writes `dataset/train` and `dataset/val`, each with an `Abnormal` and a `Normal` folder. It
deletes an existing `dataset/` folder first. The expected counts are 529 and 297 training crops, 111 and 93 validation
crops. Section 1 of [METHODS.md](METHODS.md) explains how the crops are made.

## 5. Train and evaluate

One experiment and one seed (`--exp` defaults to `focusmix`, so pass the name you want):

```bash
python src/main.py --exp focusmix_stain --seed 42
```

It writes `checkpoints/<exp>/epoch=NN-val_f1=X.ckpt` and `last.ckpt`, and a CSV log in `logs/<exp>/`. `--all` runs all 11
experiments in turn.

The three-seed comparison of the paper (seeds 42, 123 and 2025) trains and evaluates `focusmix_stain`, `no_mix` and
`focusmix`:

```bash
python src/run_multiseed.py --cnmc-dir "PKG_C_NMC 2019/C-NMC_train_merged"
```

The CoAtNet-0 baseline and the eight-view TTA ablation reuse the same script with other folders:

```bash
python src/run_multiseed.py --exps coatnet_0 --ckpt-root checkpoints_coatnet --log-root logs_coatnet \
    --results-root results/coatnet --cnmc-dir "PKG_C_NMC 2019/C-NMC_train_merged"
python src/run_multiseed.py --tta-n 8 --no-train --results-root results/multiseed_tta8 \
    --cnmc-dir "PKG_C_NMC 2019/C-NMC_train_merged"
python src/run_multiseed.py --exps coatnet_0 --tta-n 8 --no-train --ckpt-root checkpoints_coatnet \
    --results-root results/coatnet_tta8 --cnmc-dir "PKG_C_NMC 2019/C-NMC_train_merged"
```

A single checkpoint, or every checkpoint folder under `--ckpt-dir`, can be evaluated directly (use the file name that
your run produced):

```bash
python src/evaluate_external.py --ckpt checkpoints/focusmix_stain/epoch=06-val_f1=1.0000.ckpt \
    --cnmc-dir "PKG_C_NMC 2019/C-NMC_train_merged" --output-json results/my_run.json
```

Without `--ckpt`, the script evaluates the best checkpoint of every sub-folder of `--ckpt-dir` and writes one JSON file per
folder plus `summary.json` into `--results-dir`. That default is the committed `results/ablation`, so point
`--results-dir` somewhere else if you do not want to overwrite it.

The single-seed ablation of [RESULTS.md](RESULTS.md#7-single-seed-ablation) is the ten ConvNeXt V2 entries of
`EXPERIMENTS` in `src/main.py`. Train each one with `python src/main.py --exp <name>` (seed 42 is the default; `--all`
would also train `coatnet_0`), then run `evaluate_external.py` without `--ckpt` as above. The committed
`results/ablation` keeps only `summary.json`, not the per-experiment files.

| `run_multiseed.py` option | Default | Meaning |
| --- | --- | --- |
| `--exps` | `focusmix_stain no_mix focusmix` | experiments to run |
| `--seeds` | `42 123 2025` | seeds to run |
| `--data-dir` | `dataset` | ALL-IDB crops from step 4 |
| `--cnmc-dir` | `PKG_C_NMC 2019/C-NMC_train_merged` | merged C-NMC folder |
| `--tta-n` | `1` | test-time augmentation views, 1 means off, 8 is the ablation |
| `--results-root` | `results/multiseed` | folder for the per-seed JSON files and `manifest.json` |
| `--ckpt-root`, `--log-root` | `checkpoints_multiseed`, `logs_multiseed` | where checkpoints and logs go |
| `--no-train`, `--no-eval` | off | skip training or evaluation |
| `--skip-existing` | off | skip runs that already have a checkpoint or JSON file |

| `evaluate_external.py` option | Default | Meaning |
| --- | --- | --- |
| `--cnmc-dir` | required | merged C-NMC folder |
| `--ckpt` | none | one checkpoint file; omit it to scan `--ckpt-dir` |
| `--ckpt-dir` | `checkpoints` | folder with one sub-folder per experiment |
| `--data-dir` | `dataset` | ALL-IDB crops, used for the validation pass and the normalizer references |
| `--results-dir` | `results/ablation` | where the per-experiment JSON files and `summary.json` go |
| `--output-json` | none | output file when `--ckpt` is used |
| `--tta-n` | `1` | test-time augmentation views |
| `--no-macenko`, `--no-reinhard`, `--skip-val` | off | skip the Macenko pass, the Reinhard pass or the validation pass |
| `--batch-size`, `--num-workers`, `--image-size` | `32`, `2`, `224` | inference settings |
| `--ref-samples` | `100` | ALL-IDB images used for the normalizer references |
| `--device` | `auto` | `cuda`, `cpu` or `auto` |
| `--ensemble EXP ...` | none | evaluate an ensemble of the named experiments (not used in the paper) |

## 6. Aggregate, test and plot

Run the commands of [section 2](#2-check-the-committed-results) on your own result folders. `aggregate_seeds.py` writes
`aggregate.json` and `aggregate.md` into the folder of its first `--results-dir`, or into `--out-dir`.

The README banner is not part of the paper. `assets/make_banner.py` draws it from the committed result files. It needs
three IBM Plex Sans font files (SIL Open Font License 1.1), which are not in the repository; the docstring of the script
gives the download address and the command.

## 7. What to expect

| Step | Output | Compare with |
| --- | --- | --- |
| `segment_dataset.py` | 826 training and 204 validation crops | Section 1.1 of METHODS.md |
| `run_multiseed.py` | `results/multiseed/<exp>_seed<seed>.json` | the committed files of the same name |
| `aggregate_seeds.py` | `aggregate.json`, `aggregate.md` | `results/*/aggregate.*` |
| `significance_test.py` | `results/comparison/significance.md` | the paired tests of the paper |
| `plot_confusion_matrices.py` | `figures/*.png`, `figures/*.pdf` | Fig. 3 and Fig. 4 of the paper |

**Retrained numbers will not match to the last digit.** Training is not bit-reproducible (`deterministic=False`,
`cudnn.benchmark` on), and macro-F1 on C-NMC varies a lot between runs. The run of `focusmix_stain` with seed 42 in the
single-seed ablation has a macro-F1 of 0.635, while the run with the same seed in the three-seed comparison has 0.433.
Judge a reproduction by the spread over seeds in [RESULTS.md](RESULTS.md), not by one run.

Evaluation itself is close to deterministic. The original seed-42 checkpoint of `focusmix_stain`, evaluated on a CPU for
this documentation, gave a macro-F1 of 0.4328 against 0.4327 in the committed file. One of the 10,661 predictions
differs, most likely because of floating-point differences between devices.

The `checkpoint` field of the committed JSON files holds the path on the machine that produced them. Model weights are
not distributed with this repository.

## 8. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: ... requires rich` when training | the progress bar needs `rich`; run `pip install -r requirements.txt` |
| An `ImportError` or a changed API after a package update | `requirements.txt` only sets lower bounds; install the pinned versions of `requirements-tested.txt` in a fresh environment |
| `FileNotFoundError: No images found in ...` | `--cnmc-dir` must contain `all/` and `hem/` directly |
| Warnings about unauthenticated Hugging Face requests | harmless; they appear when timm downloads the ImageNet weights |
| Macenko or Reinhard evaluation is slow | both normalizers run in the main process, one image at a time; use `--no-macenko --no-reinhard` for a quick check |
| Out of memory during evaluation | lower `--batch-size`; the training batch size (32) is set in `ExperimentConfig` in `src/main.py` |
| `segment_dataset.py` finds no files | the folder names must be exactly `data/ALL_IDB1/im`, `data/ALL_IDB1/xyc` and `data/ALL_IDB2/img` |

## 9. Verification status

What was run while preparing this repository, and what was not:

| Check | Result |
| --- | --- |
| `pytest` | all tests pass on a laptop CPU in about a minute |
| `pytest` with empty Hugging Face and Torch caches and the Hub in offline mode | all tests pass and nothing is downloaded, so the tests need no internet connection |
| `aggregate_seeds.py`, `significance_test.py` | regenerate the committed `aggregate.json` files and `significance.md` identically |
| `plot_confusion_matrices.py`, `complexity_benchmark.py` | run; parameters and FLOPs equal the paper's Table V (latency was not measured again) |
| `segment_dataset.py` on the original ALL-IDB files | 826 training and 204 validation crops, as in Section 1.1 of METHODS.md |
| `evaluate_external.py` on the original seed-42 `focusmix_stain` checkpoint, on a CPU | macro-F1 0.4328 against 0.4327 in the committed file |
| `main.py`, `run_multiseed.py --no-train` and `aggregate_seeds.py` on a 20-image subset, 3 epochs, on a CPU | run end to end; this checks the code path only. The three epochs took 11 minutes, so training on a CPU is not practical |
| Full re-training of the models behind the committed results | not repeated; the committed JSON files are the record |