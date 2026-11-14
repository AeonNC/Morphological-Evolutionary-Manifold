"""Unit tests for Supervised Contrastive Loss."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.losses.supcon import SupConLoss


class TestSupConLoss:
    """Test SupCon loss functionality."""

    def test_perfect_grouping_lower_loss(self):
        """Well-grouped embeddings should have lower loss than poorly grouped."""
        supcon = SupConLoss(temperature=0.07)

        # Well-grouped: same class samples are close
        good_features = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
        ])
        labels = torch.tensor([0, 0, 1, 1])

        good_loss, _ = supcon(good_features, labels)

        # Poorly grouped: same class samples are far apart
        bad_features = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ])

        bad_loss, _ = supcon(bad_features, labels)

        assert good_loss < bad_loss

    def test_self_pairs_excluded(self):
        """Self-pairs should be excluded from loss."""
        supcon = SupConLoss(temperature=0.07)
        features = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
        labels = torch.tensor([0, 0, 1, 1])

        loss, details = supcon(features, labels)
        assert details["status"] == "computed"
        assert details["valid_anchors"] == 4

    def test_no_positive_pairs(self):
        """Batch with no positive pairs should return zero loss."""
        supcon = SupConLoss(temperature=0.07)
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        labels = torch.tensor([0, 1, 2])  # All different classes

        loss, details = supcon(features, labels)
        assert loss.item() == 0.0
        assert details["status"] == "skipped_no_positives"

    def test_missing_labels_mask(self):
        """Missing labels should be excluded."""
        supcon = SupConLoss(temperature=0.07)
        features = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
        labels = torch.tensor([0, 0, -1])  # Third is missing
        mask = torch.tensor([True, True, False])

        loss, details = supcon(features, labels, mask)
        assert details["valid_anchors"] == 2

    def test_all_missing_labels(self):
        """All missing labels should return zero loss."""
        supcon = SupConLoss(temperature=0.07)
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([-1, -1])

        loss, details = supcon(features, labels)
        assert loss.item() == 0.0

    def test_invalid_temperature_rejected(self):
        """Invalid temperature should be rejected."""
        with pytest.raises(ValueError):
            SupConLoss(temperature=0.0)
        with pytest.raises(ValueError):
            SupConLoss(temperature=-0.1)

    def test_nan_features_rejected(self):
        """NaN features should be rejected."""
        supcon = SupConLoss(temperature=0.07)
        features = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])

        with pytest.raises(ValueError):
            supcon(features, labels)

    def test_gradient_flow(self):
        """Test gradients flow through SupCon loss."""
        supcon = SupConLoss(temperature=0.07)
        features = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
        ], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])

        loss, _ = supcon(features, labels)
        loss.backward()

        assert features.grad is not None
        assert not torch.isnan(features.grad).any()


def test_supcon_half_precision_inputs_are_computed_in_float32():
    """Regression: fp16 embeddings (AMP) made masked_fill(-1e10) overflow on CUDA."""
    import torch
    from mem.losses.supcon import SupConLoss
    torch.manual_seed(0)
    f32 = torch.randn(8, 16)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    l32, _ = SupConLoss(0.07)(f32, y, None)
    l16, _ = SupConLoss(0.07)(f32.half(), y, None)
    assert l16.dtype == torch.float32 and torch.isfinite(l16)
    assert abs(float(l16) - float(l32)) < 1e-2
