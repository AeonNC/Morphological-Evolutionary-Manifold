"""Projection head and multi-task classification heads."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """Projection head for contrastive learning.

    Outputs normalized embeddings suitable for SupCon.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        """Initialize projection head.

        Args:
            input_dim: Input dimension.
            hidden_dim: Hidden dimension.
            output_dim: Output (projection) dimension.
            num_layers: Number of layers.
        """
        super().__init__()
        layers = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with L2 normalization."""
        x = self.net(x)
        return F.normalize(x, p=2, dim=1)


class TaskHead(nn.Module):
    """Single task classification head."""

    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.1) -> None:
        """Initialize task head.

        Args:
            input_dim: Input dimension.
            num_classes: Number of classes.
            dropout: Dropout rate.
        """
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.classifier(x)


class MultiTaskHeads(nn.Module):
    """Multi-task classification heads."""

    def __init__(
        self,
        input_dim: int,
        task_configs: Dict[str, Dict],
        dropout: float = 0.1,
    ) -> None:
        """Initialize multi-task heads.

        Args:
            input_dim: Input dimension.
            task_configs: Dictionary of task_name -> {num_classes, enabled}.
            dropout: Dropout rate.
        """
        super().__init__()
        self.heads = nn.ModuleDict()
        self.enabled_tasks = {}

        for task_name, config in task_configs.items():
            if config.get("enabled", False):
                num_classes = config["num_classes"]
                self.heads[task_name] = TaskHead(input_dim, num_classes, dropout)
                self.enabled_tasks[task_name] = num_classes

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for all enabled tasks.

        Args:
            x: Input features [B, D].

        Returns:
            Dictionary of task_name -> logits.
        """
        return {task_name: head(x) for task_name, head in self.heads.items()}
