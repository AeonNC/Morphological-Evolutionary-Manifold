"""Unit tests for optional backbone compatibility."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.models.backbones import (
    TinyCNNBackbone,
    ResNetBackbone,
    EfficientNetBackbone,
    ViTSmallBackbone,
    create_backbone,
)


class TestOptionalBackbones:
    """Test optional backbone compatibility."""

    def test_tinycnn_always_available(self):
        """Test TinyCNN is always available."""
        model = TinyCNNBackbone(embedding_dim=64)
        x = torch.randn(2, 3, 64, 64)
        output = model(x)
        assert output.global_features.shape == (2, 64)

    def test_resnet_wrapper(self):
        """Test ResNet wrapper (no pretrained download)."""
        model = ResNetBackbone(embedding_dim=64, pretrained=False)
        # Model is not loaded until forward — test metadata
        metadata = model.model_metadata()
        assert metadata["name"] == "ResNet-50"
        assert metadata["pretrained"] is False

    def test_efficientnet_wrapper(self):
        """Test EfficientNet wrapper."""
        model = EfficientNetBackbone(embedding_dim=64, pretrained=False)
        metadata = model.model_metadata()
        assert metadata["name"] == "EfficientNet-B0"

    def test_vit_small_wrapper(self):
        """Test ViT-Small wrapper."""
        model = ViTSmallBackbone(embedding_dim=64, pretrained=False)
        metadata = model.model_metadata()
        assert metadata["name"] == "ViT-Small/16"

    def test_create_backbone_factory(self):
        """Test backbone factory."""
        model = create_backbone("tiny_cnn", embedding_dim=64)
        assert isinstance(model, TinyCNNBackbone)

    def test_unknown_backbone_raises(self):
        """Test unknown backbone raises error."""
        with pytest.raises(ValueError):
            create_backbone("unknown_backbone")

    def test_resnet_forward_if_available(self):
        """Test ResNet forward if torchvision is available."""
        try:
            import torchvision
        except ImportError:
            pytest.skip("torchvision not available")

        model = ResNetBackbone(embedding_dim=64, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.global_features.shape == (1, 64)
