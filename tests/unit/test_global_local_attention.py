"""Unit tests for Global-Local Attention."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.models.attention import GlobalLocalAttention, NoOpGLA


class TestGlobalLocalAttention:
    """Test GLA module."""

    def test_forward_shape(self):
        """Test forward pass output shape."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 128)
        patch_feat = torch.randn(2, 10, 128)

        output, attn_weights = gla(global_feat, patch_feat)

        assert output.shape == (2, 128)
        assert attn_weights is not None

    def test_missing_patch_features_raises(self):
        """Test missing patch features raises error."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 128)

        with pytest.raises(ValueError):
            gla(global_feat, None)

    def test_wrong_dimensions_raise(self):
        """Test wrong dimensions raise error."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 64)  # Wrong dim
        patch_feat = torch.randn(2, 10, 128)

        with pytest.raises(ValueError):
            gla(global_feat, patch_feat)

    def test_nan_rejection(self):
        """Test NaN input is rejected."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 128)
        global_feat[0, 0] = float("nan")
        patch_feat = torch.randn(2, 10, 128)

        with pytest.raises(ValueError):
            gla(global_feat, patch_feat)

    def test_gradient_flow(self):
        """Test gradients flow through GLA."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 128, requires_grad=True)
        patch_feat = torch.randn(2, 10, 128, requires_grad=True)

        output, _ = gla(global_feat, patch_feat)
        loss = output.sum()
        loss.backward()

        assert global_feat.grad is not None
        assert patch_feat.grad is not None

    def test_variable_patch_count(self):
        """Test variable number of patches."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 128)

        for num_patches in [1, 5, 10, 20]:
            patch_feat = torch.randn(2, num_patches, 128)
            output, _ = gla(global_feat, patch_feat)
            assert output.shape == (2, 128)

    def test_all_zero_patch_features(self):
        """Test all-zero patch features."""
        gla = GlobalLocalAttention(embed_dim=128)
        global_feat = torch.randn(2, 128)
        patch_feat = torch.zeros(2, 10, 128)

        output, _ = gla(global_feat, patch_feat)
        assert output.shape == (2, 128)
        assert not torch.isnan(output).any()


class TestNoOpGLA:
    """Test NoOp GLA."""

    def test_passthrough(self):
        """Test NoOp passes through global features."""
        gla = NoOpGLA(embed_dim=128)
        global_feat = torch.randn(2, 128)

        output, attn = gla(global_feat, None)
        assert torch.equal(output, global_feat)
        assert attn is None
