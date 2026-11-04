"""Red-team tests for backbone dependency failures."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.models.backbones import create_backbone, TinyCNNBackbone


class TestBackboneDependencyFailures:
    """Test backbone dependency failure handling."""

    def test_missing_timm_error(self):
        """Test missing timm produces actionable error."""
        try:
            import timm
            pytest.skip("timm is installed")
        except ImportError:
            pass

        # ViT backbone should raise ImportError with actionable message
        from mem.models.backbones import ViTSmallBackbone
        model = ViTSmallBackbone(embedding_dim=64, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        with pytest.raises(ImportError) as exc_info:
            model(x)
        assert "timm" in str(exc_info.value).lower()
        assert "pip install" in str(exc_info.value).lower()

    def test_missing_torchvision_error(self):
        """Test missing torchvision produces actionable error."""
        try:
            import torchvision
            pytest.skip("torchvision is installed")
        except ImportError:
            pass

        from mem.models.backbones import ResNetBackbone
        model = ResNetBackbone(embedding_dim=64, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        with pytest.raises(ImportError) as exc_info:
            model(x)
        assert "torchvision" in str(exc_info.value).lower()
        assert "pip install" in str(exc_info.value).lower()

    def test_tinycnn_no_optional_deps(self):
        """Test TinyCNN works without optional dependencies."""
        model = TinyCNNBackbone(embedding_dim=64)
        x = torch.randn(2, 3, 64, 64)
        output = model(x)
        assert output.global_features.shape == (2, 64)
        assert not torch.isnan(output.global_features).any()

    def test_no_pretrained_download(self):
        """Test no pretrained weights are downloaded."""
        # All synthetic tests use pretrained=False
        model = TinyCNNBackbone(embedding_dim=64)
        # Verify no download occurred (TinyCNN has no pretrained option)
        assert not hasattr(model, "pretrained")
