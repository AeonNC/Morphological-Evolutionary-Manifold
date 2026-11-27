"""HED-light colour augmentation (2026-11-27 augmentation-only arm)."""
import pytest

torch = pytest.importorskip("torch")

from mem.data.locked_image_dataset import gpu_batch_transform, hed_jitter  # noqa: E402


def test_identity_parameters_round_trip():
    x = torch.rand(3, 3, 16, 16) * 0.95 + 0.02
    y = hed_jitter(x, torch.ones(3, 3), torch.zeros(3, 3))
    assert torch.allclose(x, y, atol=1e-4)


def test_hed_light_changes_colour_but_stays_in_range():
    x = torch.rand(4, 3, 16, 16) * 0.95 + 0.02
    a = torch.full((4, 3), 1.05)
    b = torch.full((4, 3), 0.05)
    y = hed_jitter(x, a, b)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert (y - x).abs().mean() > 1e-3


def test_default_transform_unchanged_and_eval_ignores_stain_aug():
    x = (torch.rand(2, 3, 8, 8) * 255).to(torch.uint8)
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    a = gpu_batch_transform(x, train=True, generator=g1)
    b = gpu_batch_transform(x, train=True, generator=g2, stain_aug="none")
    assert torch.equal(a, b)
    assert torch.equal(gpu_batch_transform(x, train=False), gpu_batch_transform(x, train=False, stain_aug="hed_light"))


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        gpu_batch_transform(torch.zeros(1, 3, 4, 4, dtype=torch.uint8), train=True, stain_aug="hsv")
