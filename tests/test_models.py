"""Experiment registry, model definitions, layer-wise learning-rate decay, label mixing and the training loss."""

import pytest
import torch

from lightning_model import (
    CoAtNetClassifier,
    ConvNeXtV2Classifier,
    LeukemiaLightningModel,
    build_param_groups,
    cutmix_mixup_batch,
)
from main import EXPERIMENTS

STAIN_CONFIGS = {
    "focusmix_stain": (0.15, 0.10, 0.5),
    "focusmix_stain_strong": (0.25, 0.15, 0.7),
    "focusmix_stain_max": (0.35, 0.20, 0.8),
}


def parameter_count(model: torch.nn.Module) -> float:
    """Number of parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def test_registry_has_the_eleven_documented_experiments() -> None:
    """Names accepted by main.py --exp."""
    assert sorted(EXPERIMENTS) == sorted(
        [
            "no_mix",
            "no_mix_mha",
            "saliency",
            "focusmix",
            "focusmix_mha",
            "focusmix_mha_strong",
            "focusmix_cam",
            "focusmix_stain",
            "focusmix_stain_strong",
            "focusmix_stain_max",
            "coatnet_0",
        ]
    )


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_shared_training_protocol(name: str) -> None:
    """Table II: every configuration shares the optimizer, loss and schedule settings."""
    cfg = EXPERIMENTS[name]
    assert (cfg.lr, cfg.weight_decay, cfg.llrd) == (1e-4, 0.05, 0.75)
    assert (cfg.batch_size, cfg.max_epochs) == (32, 30)
    assert cfg.use_focal_loss
    assert cfg.focal_gamma == 2.0
    assert cfg.warmup_epochs == (5 if cfg.use_mha else 3)


def test_stain_augmentation_settings() -> None:
    """Only the three focusmix_stain configurations use the robust augmentation, at the documented strengths."""
    for name, cfg in EXPERIMENTS.items():
        assert cfg.use_robust_aug == (name in STAIN_CONFIGS)
        if name in STAIN_CONFIGS:
            assert (cfg.stain_sigma_mean, cfg.stain_sigma_std, cfg.stain_aug_prob) == STAIN_CONFIGS[name]
            assert cfg.aug_mode == "focusmix"
            assert not cfg.use_mha


def test_baseline_uses_batch_level_cutmix_and_mixup_without_stain_augmentation() -> None:
    """The CoAtNet-0 baseline of Section II-F."""
    cfg = EXPERIMENTS["coatnet_0"]
    assert (cfg.backbone, cfg.coatnet_model_name) == ("coatnet", "coatnet_0_rw_224.sw_in1k")
    assert (cfg.mixing, cfg.aug_mode, cfg.use_robust_aug, cfg.use_mha) == ("cutmix_mixup", "none", False, False)


def test_convnext_matches_the_reported_size() -> None:
    """Table V: 27.9 M parameters, two output logits."""
    model = ConvNeXtV2Classifier(pretrained=False, use_mha=False).eval()
    assert round(parameter_count(model), 1) == 27.9
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 2)


def test_coatnet_matches_the_reported_size() -> None:
    """Table V: 26.7 M parameters."""
    assert round(parameter_count(CoAtNetClassifier(pretrained=False)), 1) == 26.7


def test_attention_block_sits_after_the_third_backbone_stage() -> None:
    """The optional multi-head attention (ablation only) works on 384-channel features of stage index 2."""
    model = ConvNeXtV2Classifier(pretrained=False, use_mha=True).eval()
    assert model.mha_stage == 2
    assert model.mha.embed_dim == 384
    assert model.mha.num_heads == 8
    with torch.no_grad():
        assert model(torch.randn(1, 3, 224, 224)).shape == (1, 2)


def test_layerwise_learning_rate_decay() -> None:
    """Head at the base rate, then 0.75 ** (4 - i) for stage i and 0.75 ** 5 for the stem."""
    model = ConvNeXtV2Classifier(pretrained=False, use_mha=False)
    rates = [group["lr"] for group in build_param_groups(model, base_lr=1e-4, weight_decay=0.05, llrd=0.75)]
    assert rates == pytest.approx([1e-4 * scale for scale in (1, 0.75**4, 0.75**3, 0.75**2, 0.75, 0.75**5)])


def test_cutmix_mixup_batch_respects_the_mixing_probability() -> None:
    """Probability 0 returns the batch untouched, probability 1 always mixes it."""
    images, labels = torch.rand(8, 3, 32, 32), torch.arange(8) % 2
    same, labels_a, labels_b, lam = cutmix_mixup_batch(images, labels, mix_prob=0.0)
    assert same is images
    assert lam == 1.0
    assert labels_a is labels_b
    mixed, labels_a, labels_b, lam = cutmix_mixup_batch(images, labels, mix_prob=1.0)
    assert mixed.shape == images.shape
    assert 0.0 <= lam <= 1.0
    assert sorted(labels_b.tolist()) == sorted(labels.tolist())


def test_training_step_gives_a_finite_loss_with_gradients() -> None:
    """One mixed batch through the weighted focal loss, then backpropagation."""
    model = LeukemiaLightningModel(pretrained=False, use_mha=False, class_weights=[0.78, 1.39])
    images = torch.randn(4, 3, 224, 224)
    targets = torch.tensor([0, 1, 0, 1])
    loss = model.training_step((images, targets, targets.flip(0), torch.tensor([1.0, 0.7, 0.7, 1.0])), 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.model.classifier.weight.grad is not None