"""MEM Representation Model wrapper.

Combines backbone, GLA, projection head, and multi-task heads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from mem.models.backbones import BackboneOutput, create_backbone
from mem.models.attention import GlobalLocalAttention, NoOpGLA
from mem.models.heads import ProjectionHead, MultiTaskHeads


@dataclass
class MEMOutput:
    """Output from MEMRepresentationModel."""
    embeddings: torch.Tensor  # [B, D]
    contrastive_embeddings: torch.Tensor  # [B, P]
    logits: Dict[str, torch.Tensor]  # task_name -> [B, num_classes]
    global_features: torch.Tensor  # [B, D]
    local_features: Optional[torch.Tensor] = None  # [B, N, D]
    attention_weights: Optional[torch.Tensor] = None  # [B, N]
    metadata: Dict[str, Any] = field(default_factory=dict)


class MEMRepresentationModel(nn.Module):
    """MEM Representation Model.

    Combines backbone, GLA, projection head, and multi-task heads.
    """

    def __init__(
        self,
        backbone_name: str = "tiny_cnn",
        embedding_dim: int = 128,
        projection_dim: int = 128,
        task_configs: Optional[Dict[str, Dict]] = None,
        use_gla: bool = True,
        dropout: float = 0.1,
        pretrained: bool = True,
    ) -> None:
        """Initialize MEM Representation Model.

        Args:
            backbone_name: Backbone name.
            embedding_dim: Embedding dimension.
            projection_dim: Projection dimension for contrastive learning.
            task_configs: Task configurations.
            use_gla: Whether to use Global-Local Attention.
            dropout: Dropout rate.
            pretrained: Whether to use pretrained backbone weights.
        """
        super().__init__()
        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.use_gla = use_gla

        # Backbone
        self.backbone = create_backbone(
            name=backbone_name,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
        )

        # GLA
        if use_gla:
            self.gla = GlobalLocalAttention(embed_dim=embedding_dim, dropout=dropout)
        else:
            self.gla = NoOpGLA(embed_dim=embedding_dim)

        # Projection head
        self.projection_head = ProjectionHead(
            input_dim=embedding_dim,
            hidden_dim=embedding_dim,
            output_dim=projection_dim,
        )

        # Multi-task heads
        if task_configs:
            self.task_heads = MultiTaskHeads(
                input_dim=embedding_dim,
                task_configs=task_configs,
                dropout=dropout,
            )
        else:
            self.task_heads = None

    def materialize(self) -> "MEMRepresentationModel":
        """Create lazily-built backbone layers now (may load pretrained weights).

        Real backbones (ResNet/EfficientNet/ViT) build their layers on first
        use. Anything that moves the model to a device or builds an optimizer
        must call this first, otherwise those parameters are created later on
        the CPU and are missing from the optimizer.
        """
        loader = getattr(self.backbone, "_load_model", None)
        if callable(loader):
            loader()
        return self

    def forward(self, images: torch.Tensor) -> MEMOutput:
        """Forward pass.

        Args:
            images: Input images [B, C, H, W].

        Returns:
            MEMOutput with embeddings, logits, and metadata.
        """
        # Backbone
        backbone_out = self.backbone(images)
        global_feat = backbone_out.global_features
        patch_feat = backbone_out.patch_features

        # GLA
        if self.use_gla and patch_feat is not None:
            fused_feat, attn_weights = self.gla(global_feat, patch_feat)
        else:
            fused_feat = global_feat
            attn_weights = None

        # Projection head
        contrastive_emb = self.projection_head(fused_feat)

        # Task heads
        logits = {}
        if self.task_heads is not None:
            logits = self.task_heads(fused_feat)

        # Metadata
        metadata = {
            "backbone_name": self.backbone_name,
            "embedding_dim": self.embedding_dim,
            "projection_dim": self.projection_dim,
            "gla_enabled": self.use_gla,
            # Whether GLA was *actually applied* this forward pass, not
            # merely whether the backbone produced patch tokens — these
            # differ whenever use_gla=False (e.g. CNN backbones, or GLA
            # deliberately disabled for a ViT backbone).
            "gla_used": self.use_gla and patch_feat is not None,
            "num_tasks": len(logits),
            "task_names": list(logits.keys()),
        }

        return MEMOutput(
            embeddings=fused_feat,
            contrastive_embeddings=contrastive_emb,
            logits=logits,
            global_features=global_feat,
            local_features=patch_feat,
            attention_weights=attn_weights,
            metadata=metadata,
        )

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "backbone_name": self.backbone_name,
            "embedding_dim": self.embedding_dim,
            "projection_dim": self.projection_dim,
            "gla_enabled": self.use_gla,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "backbone_metadata": self.backbone.model_metadata(),
        }
