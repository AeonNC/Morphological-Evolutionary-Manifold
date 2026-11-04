"""Unit tests for backbone architectures."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.models.backbones import (
    TinyCNNBackbone,
    BackboneOutput,
    create_backbone,
)


class TestTinyCNNBackbone:
    """Test TinyCNN backbone."""

    def test_forward_shape(self):
        """Test forward pass output shape."""
        model = TinyCNNBackbone(embedding_dim=128)
        x = torch.randn(2, 3, 64, 64)
        output = model(x)
        assert output.global_features.shape == (2, 128)
        assert output.patch_features is None

    def test_model_metadata(self):
        """Test model metadata."""
        model = TinyCNNBackbone(embedding_dim=128)
        metadata = model.model_metadata()
        assert metadata["name"] == "TinyCNN"
        assert metadata["embedding_dim"] == 128
        assert metadata["total_parameters"] > 0

    def test_freeze_layers(self):
        """Test layer freezing."""
        model = TinyCNNBackbone(embedding_dim=128)
        initial_trainable = model.trainable_parameter_count()
        model.freeze_layers(2)
        assert model.trainable_parameter_count() < initial_trainable
        model.unfreeze_all()
        assert model.trainable_parameter_count() == initial_trainable

    def test_create_backbone_factory(self):
        """Test backbone factory."""
        model = create_backbone("tiny_cnn", embedding_dim=64)
        assert isinstance(model, TinyCNNBackbone)
        assert model.embedding_dim == 64

    def test_unknown_backbone_raises(self):
        """Test unknown backbone raises error."""
        with pytest.raises(ValueError):
            create_backbone("unknown_backbone")
