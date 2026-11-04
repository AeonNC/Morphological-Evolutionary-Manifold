"""Global-Local Attention module for combining global and local features.

Works with ViT patch tokens. Provides documented fallback for CNN backbones.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalLocalAttention(nn.Module):
    """Global-Local Attention with gated fusion.

    Combines global cell morphology context from a global/CLS representation
    with local patch-level morphology information from ViT patch tokens.
    """

    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.1,
        num_heads: int = 4,
    ) -> None:
        """Initialize GLA.

        Args:
            embed_dim: Embedding dimension.
            dropout: Dropout rate.
            num_heads: Number of attention heads.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # Global projection
        self.global_proj = nn.Linear(embed_dim, embed_dim)
        self.global_norm = nn.LayerNorm(embed_dim)

        # Local projection
        self.local_proj = nn.Linear(embed_dim, embed_dim)
        self.local_norm = nn.LayerNorm(embed_dim)

        # Attention for local pooling
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Gated fusion
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
            nn.Sigmoid(),
        )

        # Output projection
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.output_norm = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        global_features: torch.Tensor,
        patch_features: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Forward pass.

        Args:
            global_features: [B, D] global features.
            patch_features: [B, N, D] patch features (optional).
            patch_mask: [B, N] mask for valid patches (optional).

        Returns:
            Tuple of (fused_embedding [B, D], attention_weights [B, N] or None).

        Raises:
            ValueError: If patch_features is None when GLA is enabled.
        """
        batch_size = global_features.size(0)

        # Validate inputs
        if global_features.ndim != 2:
            raise ValueError(
                f"global_features must be [B, D], got shape {global_features.shape}"
            )

        if global_features.size(1) != self.embed_dim:
            raise ValueError(
                f"global_features dim mismatch: expected {self.embed_dim}, got {global_features.size(1)}"
            )

        if patch_features is None:
            raise ValueError(
                "GLA requires patch_features but got None. "
                "Use a ViT backbone or disable GLA for CNN backbones."
            )

        if patch_features.ndim != 3:
            raise ValueError(
                f"patch_features must be [B, N, D], got shape {patch_features.shape}"
            )

        if patch_features.size(0) != batch_size:
            raise ValueError(
                f"Batch size mismatch: global {batch_size}, patch {patch_features.size(0)}"
            )

        if patch_features.size(2) != self.embed_dim:
            raise ValueError(
                f"Embedding dim mismatch: expected {self.embed_dim}, got {patch_features.size(2)}"
            )

        # Check for NaN/Inf
        if torch.isnan(global_features).any() or torch.isinf(global_features).any():
            raise ValueError("global_features contains NaN or Inf")
        if torch.isnan(patch_features).any() or torch.isinf(patch_features).any():
            raise ValueError("patch_features contains NaN or Inf")

        # Global projection
        global_proj = self.global_norm(self.global_proj(global_features))

        # Local attention pooling
        # Use global feature as query
        query = global_proj.unsqueeze(1)  # [B, 1, D]
        key_value = self.local_proj(patch_features)  # [B, N, D]
        key_value = self.local_norm(key_value)

        # Apply mask if provided
        attn_mask = None
        if patch_mask is not None:
            attn_mask = ~patch_mask  # [B, N] — True means ignore

        # Attention
        attn_output, attn_weights = self.attention(
            query=query,
            key=key_value,
            value=key_value,
            attn_mask=attn_mask,
            need_weights=True,
        )

        local_pooled = attn_output.squeeze(1)  # [B, D]
        local_pooled = self.dropout(local_pooled)

        # Gated fusion
        combined = torch.cat([global_proj, local_pooled], dim=-1)  # [B, 2D]
        gate = self.gate(combined)  # [B, 1]

        # Fused output
        fused = gate * local_pooled + (1 - gate) * global_proj
        output = self.output_norm(self.output_proj(fused))

        return output, attn_weights


class NoOpGLA(nn.Module):
    """No-op GLA for CNN backbones without patch tokens.

    Simply passes through global features.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim

    def forward(
        self,
        global_features: torch.Tensor,
        patch_features: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Pass through global features."""
        return global_features, None
