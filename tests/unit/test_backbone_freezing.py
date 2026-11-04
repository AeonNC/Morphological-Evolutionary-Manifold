"""Unit tests for backbone freeze/unfreeze behavior."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.models.backbones import TinyCNNBackbone, ResNetBackbone
from mem.models.freezing import (
    freeze_backbone,
    unfreeze_backbone,
    get_parameter_count_report,
)


class TestBackboneFreezing:
    """Test freeze/unfreeze behavior."""

    def test_tinycnn_freeze_unfreeze(self):
        """Test TinyCNN freeze/unfreeze."""
        model = TinyCNNBackbone(embedding_dim=64)
        initial_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Freeze all
        freeze_backbone(model)
        frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert frozen_trainable == 0

        # Unfreeze all
        unfreeze_backbone(model)
        unfrozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert unfrozen_trainable == initial_trainable

    def test_parameter_count_report(self):
        """Test parameter count report."""
        model = TinyCNNBackbone(embedding_dim=64)
        report = get_parameter_count_report(model)
        assert report["total_parameters"] > 0
        assert report["trainable_parameters"] == report["total_parameters"]
        assert report["frozen_parameters"] == 0

        freeze_backbone(model)
        report = get_parameter_count_report(model)
        assert report["trainable_parameters"] == 0
        assert report["frozen_parameters"] == report["total_parameters"]

    def test_resnet_freeze_unfreeze(self):
        """Test ResNet freeze/unfreeze."""
        model = ResNetBackbone(embedding_dim=64, pretrained=False)
        # Don't load model — just test the API
        initial_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        freeze_backbone(model)
        frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert frozen_trainable == 0

        unfreeze_backbone(model)
        unfrozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert unfrozen_trainable == initial_trainable
