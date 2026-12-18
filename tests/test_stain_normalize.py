"""Test-time stain normalizers (Reinhard and Macenko) and the reference-statistics helper."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from stain_normalize import MacenkoNormalizer, ReinhardNormalizer, compute_reference_from_dir

STAINS = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])


def stained_image(seed: int, hematoxylin: float = 1.0, eosin: float = 1.0, size: int = 64) -> np.ndarray:
    """Synthetic two-stain image: optical density is a mix of a hematoxylin and an eosin vector."""
    rng = np.random.default_rng(seed)
    concentration = np.stack(
        [rng.gamma(2.0, 0.4, (size, size)) * hematoxylin, rng.gamma(2.0, 0.3, (size, size)) * eosin], axis=-1
    )
    return (255 * np.exp(-(concentration @ STAINS))).clip(0, 255).astype(np.uint8)


def lab_mean(image: np.ndarray) -> np.ndarray:
    """Per-channel mean in LAB space."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32).mean(axis=(0, 1))


def test_reinhard_moves_the_color_statistics_to_the_reference() -> None:
    """After Reinhard normalization the LAB means are much closer to the reference than before."""
    reference, source = stained_image(2), stained_image(1, hematoxylin=1.6, eosin=0.6)
    normalized = ReinhardNormalizer().fit(reference).transform(source)
    assert normalized.shape == source.shape
    assert normalized.dtype == np.uint8
    before = np.abs(lab_mean(source) - lab_mean(reference)).sum()
    after = np.abs(lab_mean(normalized) - lab_mean(reference)).sum()
    assert after < 0.2 * before


@pytest.mark.parametrize("normalizer", [ReinhardNormalizer(), MacenkoNormalizer()], ids=["reinhard", "macenko"])
def test_normalizing_the_reference_itself_changes_little(normalizer: ReinhardNormalizer | MacenkoNormalizer) -> None:
    """Fitting on an image and transforming the same image is close to the identity."""
    image = stained_image(2)
    result = normalizer.fit(image).transform(image)
    assert np.abs(result.astype(int) - image.astype(int)).mean() < 2


@pytest.mark.parametrize("normalizer", [ReinhardNormalizer(), MacenkoNormalizer()], ids=["reinhard", "macenko"])
def test_transform_before_fit_raises(normalizer: ReinhardNormalizer | MacenkoNormalizer) -> None:
    """The normalizers refuse to run without reference statistics."""
    with pytest.raises(RuntimeError):
        normalizer.transform(stained_image(0))


def test_reference_statistics_mix_both_classes_and_are_reproducible(tmp_path: Path) -> None:
    """The LAB statistics lie between the two class folders and are the same for a fixed seed."""
    rng = np.random.default_rng(0)
    lightness = {}
    for name, offset in (("Abnormal", 40), ("Normal", 160)):
        (tmp_path / name).mkdir()
        images = [(offset + rng.integers(0, 60, (40, 40, 3))).astype(np.uint8) for _ in range(6)]
        for index, pixels in enumerate(images):
            Image.fromarray(pixels).save(tmp_path / name / f"{index}.png")
        lightness[name] = np.mean([lab_mean(pixels)[0] for pixels in images])
    first = compute_reference_from_dir(str(tmp_path), n_samples=8, image_size=32, seed=1)
    second = compute_reference_from_dir(str(tmp_path), n_samples=8, image_size=32, seed=1)
    image, mean, std = first
    assert image.shape == (32, 32, 3)
    assert mean.shape == std.shape == (3,)
    assert lightness["Abnormal"] + 20 < mean[0] < lightness["Normal"] - 20
    for left, right in zip(first, second, strict=True):
        assert np.array_equal(left, right)