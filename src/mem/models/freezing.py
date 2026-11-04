"""Freeze/unfreeze policy for backbones.

Consistent API across CNN and ViT backbones.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


def freeze_backbone(backbone: nn.Module) -> Dict[str, Any]:
    """Freeze all backbone parameters.

    Args:
        backbone: Backbone module.

    Returns:
        Freeze report.
    """
    frozen_count = 0
    total_count = 0
    for param in backbone.parameters():
        total_count += 1
        if param.requires_grad:
            param.requires_grad = False
            frozen_count += 1

    return {
        "frozen": True,
        "frozen_parameters": frozen_count,
        "total_parameters": total_count,
    }


def unfreeze_backbone(backbone: nn.Module) -> Dict[str, Any]:
    """Unfreeze all backbone parameters.

    Args:
        backbone: Backbone module.

    Returns:
        Unfreeze report.
    """
    unfrozen_count = 0
    for param in backbone.parameters():
        if not param.requires_grad:
            param.requires_grad = True
            unfrozen_count += 1

    return {
        "frozen": False,
        "unfrozen_parameters": unfrozen_count,
    }


def freeze_vit_blocks(backbone: nn.Module, num_blocks: int) -> Dict[str, Any]:
    """Freeze first n ViT transformer blocks.

    Args:
        backbone: ViT backbone module.
        num_blocks: Number of blocks to freeze.

    Returns:
        Freeze report.
    """
    frozen_blocks = []
    total_blocks = 0

    # Find transformer blocks
    blocks = None
    if hasattr(backbone, "blocks"):
        blocks = backbone.blocks
    elif hasattr(backbone, "model") and hasattr(backbone.model, "blocks"):
        blocks = backbone.model.blocks

    if blocks is None:
        return {
            "frozen": False,
            "reason": "Could not find transformer blocks",
            "frozen_blocks": [],
        }

    total_blocks = len(blocks)
    for i, block in enumerate(blocks):
        if i < num_blocks:
            for param in block.parameters():
                param.requires_grad = False
            frozen_blocks.append(i)

    return {
        "frozen": True,
        "frozen_blocks": frozen_blocks,
        "total_blocks": total_blocks,
        "num_blocks_requested": num_blocks,
    }


def get_trainable_parameter_count(model: nn.Module) -> int:
    """Get count of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_frozen_parameter_count(model: nn.Module) -> int:
    """Get count of frozen parameters."""
    return sum(p.numel() for p in model.parameters() if not p.requires_grad)


def get_parameter_count_report(model: nn.Module) -> Dict[str, Any]:
    """Get parameter count report."""
    trainable = get_trainable_parameter_count(model)
    frozen = get_frozen_parameter_count(model)
    total = trainable + frozen

    return {
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "total_parameters": total,
        "trainable_percentage": round(100 * trainable / max(total, 1), 2),
    }
