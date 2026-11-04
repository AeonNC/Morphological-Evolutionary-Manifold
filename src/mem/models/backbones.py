"""Modular backbone architectures for morphology representation learning.

All heavyweight imports (torchvision, timm, transformers) are lazy.
CPU-safe tiny backbone always exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class BackboneOutput:
    """Output from a backbone."""
    global_features: torch.Tensor  # [B, D]
    patch_features: Optional[torch.Tensor] = None  # [B, N, D]
    raw_features: Optional[Dict[str, torch.Tensor]] = None


class TinyCNNBackbone(nn.Module):
    """Tiny CNN backbone for CPU smoke tests.

    Always available, no external dependencies beyond torch.
    """

    def __init__(self, in_channels: int = 3, embedding_dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(128, embedding_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features."""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.projection(x)

    def forward(self, x: torch.Tensor) -> BackboneOutput:
        """Forward pass."""
        global_feat = self.forward_features(x)
        return BackboneOutput(global_features=global_feat, patch_features=None)

    def freeze_layers(self, n: int) -> None:
        """Freeze first n layers."""
        for i, param in enumerate(self.parameters()):
            if i < n:
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True

    def trainable_parameter_count(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "name": "TinyCNN",
            "embedding_dim": self.embedding_dim,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": self.trainable_parameter_count(),
        }


class ResNetBackbone(nn.Module):
    """ResNet-50 backbone wrapper with lazy torchvision import."""

    def __init__(self, embedding_dim: int = 512, pretrained: bool = True) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self._pretrained = pretrained
        self._model = None
        self._loaded = False

    def _load_model(self) -> None:
        """Lazy load ResNet-50."""
        if self._loaded:
            return
        try:
            import torchvision.models as models
            weights = models.ResNet50_Weights.DEFAULT if self._pretrained else None
            base_model = models.resnet50(weights=weights)
            # Remove final FC layer
            self._model = nn.Sequential(*list(base_model.children())[:-1])
            self._in_features = base_model.fc.in_features
            self._projection = nn.Linear(self._in_features, self.embedding_dim)
            self._loaded = True
        except ImportError as e:
            raise ImportError(
                "torchvision is required for ResNet backbone. "
                "Install with: pip install torchvision"
            ) from e

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features."""
        self._load_model()
        x = self._model(x)
        x = x.view(x.size(0), -1)
        return self._projection(x)

    def forward(self, x: torch.Tensor) -> BackboneOutput:
        """Forward pass."""
        global_feat = self.forward_features(x)
        return BackboneOutput(global_features=global_feat, patch_features=None)

    def freeze_layers(self, n: int) -> None:
        """Freeze first n layers."""
        self._load_model()
        for i, param in enumerate(self.parameters()):
            if i < n:
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True

    def trainable_parameter_count(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "name": "ResNet-50",
            "embedding_dim": self.embedding_dim,
            "pretrained": self._pretrained,
            "loaded": self._loaded,
        }


class EfficientNetBackbone(nn.Module):
    """EfficientNet-B0 backbone wrapper with lazy timm import."""

    def __init__(self, embedding_dim: int = 512, pretrained: bool = True) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self._pretrained = pretrained
        self._model = None
        self._loaded = False

    def _load_model(self) -> None:
        """Lazy load EfficientNet-B0."""
        if self._loaded:
            return
        try:
            import timm
            self._model = timm.create_model(
                "efficientnet_b0", pretrained=self._pretrained, num_classes=0
            )
            self._in_features = self._model.num_features
            self._projection = nn.Linear(self._in_features, self.embedding_dim)
            self._loaded = True
        except ImportError as e:
            raise ImportError(
                "timm is required for EfficientNet backbone. "
                "Install with: pip install timm"
            ) from e

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features."""
        self._load_model()
        x = self._model(x)
        return self._projection(x)

    def forward(self, x: torch.Tensor) -> BackboneOutput:
        """Forward pass."""
        global_feat = self.forward_features(x)
        return BackboneOutput(global_features=global_feat, patch_features=None)

    def freeze_layers(self, n: int) -> None:
        """Freeze first n layers."""
        self._load_model()
        for i, param in enumerate(self.parameters()):
            if i < n:
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True

    def trainable_parameter_count(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "name": "EfficientNet-B0",
            "embedding_dim": self.embedding_dim,
            "pretrained": self._pretrained,
            "loaded": self._loaded,
        }


class ViTSmallBackbone(nn.Module):
    """ViT-Small/16 backbone wrapper with lazy timm import."""

    def __init__(self, embedding_dim: int = 384, pretrained: bool = True) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self._pretrained = pretrained
        self._model = None
        self._loaded = False

    def _load_model(self) -> None:
        """Lazy load ViT-Small/16."""
        if self._loaded:
            return
        try:
            import timm
            self._model = timm.create_model(
                "vit_small_patch16_224", pretrained=self._pretrained, num_classes=0
            )
            self._in_features = self._model.num_features
            self._projection = nn.Linear(self._in_features, self.embedding_dim)
            self._loaded = True
        except ImportError as e:
            raise ImportError(
                "timm is required for ViT backbone. "
                "Install with: pip install timm"
            ) from e

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global features (CLS token)."""
        self._load_model()
        # Get patch tokens and CLS token
        features = self._model.forward_features(x)
        if features.ndim == 3:
            # [B, N, D] — take CLS token (first token)
            cls_feat = features[:, 0, :]
        else:
            cls_feat = features
        return self._projection(cls_feat)

    def forward(self, x: torch.Tensor) -> BackboneOutput:
        """Forward pass with patch tokens."""
        self._load_model()
        features = self._model.forward_features(x)
        if features.ndim == 3:
            patch_tokens = features  # [B, N, D]
            cls_feat = features[:, 0, :]
        else:
            patch_tokens = None
            cls_feat = features
        global_feat = self._projection(cls_feat)
        return BackboneOutput(
            global_features=global_feat,
            patch_features=patch_tokens,
        )

    def freeze_layers(self, n: int) -> None:
        """Freeze first n layers."""
        self._load_model()
        for i, param in enumerate(self.parameters()):
            if i < n:
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True

    def trainable_parameter_count(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "name": "ViT-Small/16",
            "embedding_dim": self.embedding_dim,
            "pretrained": self._pretrained,
            "loaded": self._loaded,
        }


def create_backbone(
    name: str,
    embedding_dim: int = 512,
    pretrained: bool = True,
) -> nn.Module:
    """Factory function to create a backbone.

    Args:
        name: Backbone name ("tiny_cnn", "resnet50", "efficientnet_b0", "vit_small").
        embedding_dim: Embedding dimension.
        pretrained: Whether to use pretrained weights.

    Returns:
        Backbone module.

    Raises:
        ValueError: If backbone name is unknown.
    """
    name = name.lower()
    if name == "tiny_cnn":
        return TinyCNNBackbone(embedding_dim=embedding_dim)
    elif name == "resnet50":
        return ResNetBackbone(embedding_dim=embedding_dim, pretrained=pretrained)
    elif name == "efficientnet_b0":
        return EfficientNetBackbone(embedding_dim=embedding_dim, pretrained=pretrained)
    elif name == "vit_small":
        return ViTSmallBackbone(embedding_dim=embedding_dim, pretrained=pretrained)
    else:
        raise ValueError(
            f"Unknown backbone: {name}. "
            f"Available: tiny_cnn, resnet50, efficientnet_b0, vit_small"
        )
