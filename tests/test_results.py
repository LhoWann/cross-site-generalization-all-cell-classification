"""The committed result files must reproduce the numbers reported in the paper."""

import json
from collections import defaultdict
from pathlib import Path

import pytest

from aggregate_seeds import aggregate, collect
from significance_test import MODELS, load_per_seed_f1, paired_stats

RESULTS = Path(__file__).resolve().parents[1] / "results"
CONDITIONS = ("cnmc_no_norm", "cnmc_macenko", "cnmc_reinhard")

# Table III: macro-F1 mean and std, accuracy, recall of abnormal and normal cells (%), domain-shift gap.
TABLE_III = [
    ("coatnet", "coatnet_0", 0.4185, 0.0223, 0.659, 95.1, 3.2, 0.341),
    ("multiseed", "no_mix", 0.5636, 0.0817, 0.634, 68.4, 52.5, 0.366),
    ("multiseed", "focusmix_stain", 0.5535, 0.1189, 0.570, 48.4, 75.5, 0.430),
]

# Section III-F: effect size and paired-t p-value of each comparison (a vs b).
SIGNIFICANCE = [
    ("focusmix_stain", "coatnet_0", 1.35, 0.145),
    ("no_mix", "coatnet_0", 1.63, 0.106),
    ("focusmix_stain", "no_mix", -0.08, 0.899),
    ("focusmix_stain", "focusmix", 0.80, 0.300),
]


def load(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("folder", "exp", "f1", "f1_std", "acc", "rec_abn", "rec_norm", "gap"), TABLE_III)
def test_headline_table_matches_paper(
    folder: str, exp: str, f1: float, f1_std: float, acc: float, rec_abn: float, rec_norm: float, gap: float
) -> None:
    """Table III: C-NMC, no test-time normalization, no TTA, mean over seeds 42, 123 and 2025."""
    agg = load(RESULTS / folder / "aggregate.json")[exp]
    cell = agg["cnmc_no_norm"]
    assert agg["n_tta"] == 1
    assert agg["seeds"] == [42, 123, 2025]
    assert round(cell["f1_macro_mean"], 4) == f1
    assert round(cell["f1_macro_std"], 4) == f1_std
    assert round(cell["accuracy_mean"], 3) == acc
    assert round(cell["recall_abnormal_mean"] * 100, 1) == rec_abn
    assert round(cell["recall_normal_mean"] * 100, 1) == rec_norm
    assert round(agg["domain_shift_gap_mean"], 3) == gap
    assert agg["val_f1_mean"] == 1.0


def test_per_seed_macro_f1_of_the_proposed_model() -> None:
    """The three per-seed values behind the 0.5535 ± 0.1189 entry of Table III."""
    f1 = load_per_seed_f1("focusmix_stain", RESULTS / "multiseed", "cnmc_no_norm")
    assert {seed: round(value, 4) for seed, value in f1.items()} == {42: 0.4327, 123: 0.6703, 2025: 0.5576}


@pytest.mark.parametrize("path", sorted(RESULTS.glob("*/*_seed*.json")), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_run_used_the_full_external_set(path: Path) -> None:
    """Each per-seed file covers all 10,661 C-NMC cells (7,272 ALL and 3,389 HEM) and the 204 validation crops."""
    data = load(path)
    assert data["in_domain_val"]["n_samples"] == 204
    for condition in CONDITIONS:
        assert data[condition]["n_samples"] == 10661
        assert [sum(row) for row in data[condition]["confusion_matrix"]] == [7272, 3389]


@pytest.mark.parametrize(
    "folders",
    [("multiseed",), ("coatnet",), ("multiseed_tta8",), ("coatnet_tta8",), ("multiseed", "coatnet")],
    ids="+".join,
)
def test_committed_aggregates_are_reproducible(folders: tuple[str, ...]) -> None:
    """aggregate_seeds.py applied to the per-seed files gives the committed aggregate.json."""
    runs = defaultdict(list)
    for folder in folders:
        for exp, entries in collect(RESULTS / folder).items():
            runs[exp].extend(entries)
    committed = RESULTS / ("comparison" if len(folders) > 1 else folders[0]) / "aggregate.json"
    assert aggregate(runs) == load(committed)


@pytest.mark.parametrize(("a", "b", "cohen_d", "t_p"), SIGNIFICANCE)
def test_paired_tests_match_paper(a: str, b: str, cohen_d: float, t_p: float) -> None:
    """Cohen's d_z and the paired t-test p-value of the three-seed comparison."""
    folders = dict(MODELS)
    f1_a = load_per_seed_f1(a, RESULTS.parent / folders[a], "cnmc_no_norm")
    f1_b = load_per_seed_f1(b, RESULTS.parent / folders[b], "cnmc_no_norm")
    _, _, _, _, _, d_z, t_value, _ = paired_stats(f1_a, f1_b)
    assert round(d_z, 2) == cohen_d
    assert round(t_value, 3) == t_p


def test_wilcoxon_cannot_reach_significance_with_three_seeds() -> None:
    """With n = 3 the smallest two-sided exact Wilcoxon p-value is 0.25."""
    higher = {1: 0.9, 2: 0.8, 3: 0.7}
    lower = {1: 0.1, 2: 0.2, 3: 0.3}
    assert paired_stats(higher, lower)[-1] == pytest.approx(0.25)