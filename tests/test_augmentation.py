"""Training-time augmentations: saliency map, FocusAugMix, SaliencyMix and ReinhardJitter, plus class weights."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from skimage.segmentation import slic

from data_module import LeukemiaDataModule, ReinhardJitter, compute_saliency_map, focus_aug_mix, saliency_mix


def smooth_image(phase: float, size: int = 96) -> np.ndarray:
    """Smooth colored pattern that SLIC splits into about fifty superpixels."""
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    channels = [
        128 + 100 * np.sin(xx / 9 + phase),
        128 + 100 * np.cos(yy / 7 - phase),
        128 + 100 * np.sin((xx + yy) / 11 + 2 * phase),
    ]
    return np.stack(channels, axis=-1).clip(0, 255).astype(np.uint8)


@pytest.fixture
def image_pair() -> tuple[np.ndarray, np.ndarray]:
    """Image A and a partner B that has a noisy, high-saliency square in the middle."""
    partner = smooth_image(1.3)
    partner[30:60, 30:60] = np.random.default_rng(1).integers(0, 256, (30, 30, 3), dtype=np.uint8)
    return smooth_image(0.0), partner


def test_saliency_map_is_a_normalized_float_image() -> None:
    """Spectral-residual saliency has the image size, float32 type and a range of exactly [0, 1]."""
    saliency = compute_saliency_map(smooth_image(0.5))
    assert saliency.shape == (96, 96)
    assert saliency.dtype == np.float32
    assert saliency.min() >= 0.0
    assert saliency.max() == pytest.approx(1.0)


def test_focus_aug_mix_pastes_the_partner_segments_with_the_highest_saliency(
    image_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    """The quarter of A's superpixels where the partner's saliency is highest is replaced by the partner."""
    image_a, image_b = image_pair
    mixed, lam = focus_aug_mix(image_a, image_b, n_segments=50, paste_ratio=0.25)
    segments = slic(image_a, n_segments=50, compactness=10.0, start_label=0, channel_axis=2)
    ids = np.unique(segments)
    saliency = compute_saliency_map(image_b)
    scores = np.array([saliency[segments == segment_id].mean() for segment_id in ids])
    top = ids[np.argsort(scores)[::-1][: max(1, int(len(ids) * 0.25))]]
    pasted = np.isin(segments, top)
    assert np.array_equal(mixed[pasted], image_b[pasted])
    assert np.array_equal(mixed[~pasted], image_a[~pasted])
    assert lam == pytest.approx(1 - pasted.mean())
    assert 0.6 < lam < 0.9


def test_saliency_mix_pastes_one_square_patch(image_pair: tuple[np.ndarray, np.ndarray]) -> None:
    """SaliencyMix replaces a quarter of the image with a square patch of the partner."""
    image_a, image_b = image_pair
    mixed, lam = saliency_mix(image_a, image_b, patch_ratio=0.25)
    changed = (mixed != image_a).any(axis=2)
    rows, cols = np.where(changed)
    box_area = (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)
    assert lam == pytest.approx(0.75, abs=0.02)
    assert changed.mean() == pytest.approx(1 - lam, abs=0.02)
    assert box_area == pytest.approx(changed.sum(), rel=0.02)


def test_reinhard_jitter_without_noise_is_nearly_the_identity() -> None:
    """With both sigmas at zero only the LAB round trip changes pixel values, by a few gray levels."""
    image = Image.fromarray(smooth_image(0.2))
    jittered = ReinhardJitter(sigma_mean=0.0, sigma_std=0.0)(image)
    assert np.abs(np.array(jittered).astype(int) - np.array(image).astype(int)).mean() < 1.5


def test_reinhard_jitter_changes_the_color_statistics() -> None:
    """Strong jitter shifts the image colors well beyond the round-trip error."""
    np.random.seed(0)
    image = Image.fromarray(smooth_image(0.2))
    jittered = ReinhardJitter(sigma_mean=0.35, sigma_std=0.2)(image)
    assert np.abs(np.array(jittered).astype(int) - np.array(image).astype(int)).mean() > 5


def test_class_weights_are_inverse_class_frequency(tmp_path: Path) -> None:
    """Weights are n_samples / (n_classes * n_class): the rarer class gets the larger weight."""
    counts = {"Abnormal": 6, "Normal": 2}
    for split in ("train", "val"):
        for name, count in counts.items():
            (tmp_path / split / name).mkdir(parents=True)
            for index in range(count):
                Image.fromarray(smooth_image(index)).save(tmp_path / split / name / f"{index}.png")
    module = LeukemiaDataModule(data_dir=str(tmp_path), num_workers=0)
    module.setup()
    assert module.classes == ["Abnormal", "Normal"]
    assert torch.allclose(module.get_class_weights(), torch.tensor([8 / (2 * 6), 8 / (2 * 2)]))