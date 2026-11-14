"""Supervised Contrastive Loss with missing-label support.

Mathematically correct and numerically stable.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss.

    Supports:
    - Multiple positive samples per anchor
    - Missing labels (mask)
    - No-positive case (excludes affected anchors)
    - Numerical stability

    Single/multi-view contract: ``forward`` takes one flat batch of
    ``[B, D]`` embeddings and ``[B]`` labels — there is no separate "view"
    axis. A single-view batch is simply one embedding per sample. For
    multi-view SupCon (e.g. two augmented views of each image), the caller
    is responsible for concatenating all views into that same flat ``[B,
    D]``/``[B]`` shape *before* calling this loss, with each view's label
    set equal to its source sample's label — the loss then naturally treats
    same-label views (including a sample's own second view) as positives of
    one another via the standard label-equality positive mask. This module
    does not itself track which embeddings came from which original image.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        """Initialize SupCon loss.

        Args:
            temperature: Temperature parameter.
        """
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """Compute SupCon loss.

        Args:
            features: [B, D] projection embeddings.
            labels: [B] class labels (-1 for missing).
            mask: [B] boolean mask (True = valid label).

        Returns:
            Tuple of (loss, details_dict).
        """
        # Validate inputs
        if features.ndim != 2:
            raise ValueError(f"features must be [B, D], got {features.shape}")
        if labels.ndim != 1:
            raise ValueError(f"labels must be [B], got {labels.shape}")
        if features.size(0) != labels.size(0):
            raise ValueError(
                f"Batch size mismatch: features {features.size(0)}, labels {labels.size(0)}"
            )

        # Check for NaN/Inf
        if torch.isnan(features).any() or torch.isinf(features).any():
            raise ValueError("features contains NaN or Inf")

        batch_size = features.size(0)

        # Create valid mask
        if mask is None:
            mask = labels >= 0  # -1 is missing

        valid_count = mask.sum().item()
        if valid_count < 2:
            # Not enough valid samples for contrastive learning
            return torch.tensor(0.0, device=features.device), {
                "valid_anchors": 0,
                "status": "skipped_insufficient_valid",
            }

        # Filter to valid samples only
        valid_features = features[mask]
        valid_labels = labels[mask]

        # Compute in float32 regardless of autocast/AMP: with fp16 features the
        # similarity/T can overflow and the self-pair mask value is not
        # representable (observed on a T4: "value cannot be converted to Half").
        with torch.autocast(device_type=valid_features.device.type, enabled=False):
            valid_features = F.normalize(valid_features.float(), p=2, dim=1)
            sim_matrix = torch.matmul(valid_features, valid_features.T) / self.temperature

        # Create positive mask (same class)
        pos_mask = torch.eq(valid_labels.unsqueeze(0), valid_labels.unsqueeze(1)).float()

        # Exclude self-pairs
        self_mask = torch.eye(valid_features.size(0), device=features.device)
        pos_mask = pos_mask - self_mask

        # Check for anchors with no positives
        pos_count = pos_mask.sum(dim=1)
        anchors_with_pos = pos_count > 0

        if not anchors_with_pos.any():
            # No positive pairs in batch
            return torch.tensor(0.0, device=features.device), {
                "valid_anchors": int(anchors_with_pos.sum().item()),
                "status": "skipped_no_positives",
            }

        # Compute loss only for anchors with positives
        # Use log-sum-exp for numerical stability
        # Mask self-pairs with large negative value before logsumexp
        masked_sim = sim_matrix.masked_fill(self_mask.bool(), torch.finfo(sim_matrix.dtype).min)
        log_denom = torch.logsumexp(masked_sim, dim=1)  # [B]

        # Log probability for each pair: log(exp(sim(i,p)/T) / sum_{a != i} exp(sim(i,a)/T))
        # = sim(i,p)/T - log_denom[i]
        log_prob = sim_matrix - log_denom.unsqueeze(1)  # [B, B]

        # For each anchor, average log-prob over its positives
        pos_log_prob = log_prob * pos_mask  # Zero out non-positives [B, B]
        loss_per_anchor = -pos_log_prob.sum(dim=1) / (pos_count + 1e-10)  # [B]

        # Average over anchors with positives
        loss = loss_per_anchor[anchors_with_pos].mean()

        details = {
            "valid_anchors": int(anchors_with_pos.sum().item()),
            "total_valid": int(valid_count),
            "status": "computed",
        }

        return loss, details


class MultiTaskLoss(nn.Module):
    """Multi-task loss with missing-label-safe handling."""

    def __init__(
        self,
        task_configs: Dict[str, Dict],
        supcon_loss: Optional[SupConLoss] = None,
        lambda_supcon: float = 1.0,
        lambda_reg: float = 0.0,
    ) -> None:
        """Initialize multi-task loss.

        Args:
            task_configs: Task configurations with loss_weight.
            supcon_loss: Optional SupCon loss.
            lambda_supcon: Weight for SupCon loss.
            lambda_reg: Weight for regularization.
        """
        super().__init__()
        self.task_configs = task_configs
        self.supcon_loss = supcon_loss
        self.lambda_supcon = lambda_supcon
        self.lambda_reg = lambda_reg

        # Validate lambdas
        if lambda_supcon < 0 or lambda_reg < 0:
            raise ValueError("Loss weights must be non-negative")

    def forward(
        self,
        logits: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        label_masks: Dict[str, torch.Tensor],
        contrastive_features: Optional[torch.Tensor] = None,
        supcon_labels: Optional[torch.Tensor] = None,
        supcon_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """Compute multi-task loss.

        Args:
            logits: Dictionary of task_name -> logits.
            labels: Dictionary of task_name -> labels.
            label_masks: Dictionary of task_name -> masks.
            contrastive_features: Projection embeddings for SupCon.
            supcon_labels: Labels for SupCon.
            supcon_mask: Mask for SupCon labels.

        Returns:
            Tuple of (total_loss, details_dict).
        """
        total_loss = torch.tensor(0.0)
        task_losses = {}
        task_details = {}

        # Task losses
        for task_name, task_logits in logits.items():
            task_config = self.task_configs.get(task_name, {})
            loss_weight = task_config.get("loss_weight", 1.0)

            task_labels = labels.get(task_name)
            task_mask = label_masks.get(task_name)

            if task_labels is None or task_mask is None:
                continue

            # Only compute loss for valid labels
            if task_mask.sum() == 0:
                task_losses[task_name] = torch.tensor(0.0)
                task_details[task_name] = {"status": "skipped_no_valid_labels"}
                continue

            # Compute cross-entropy loss for valid samples only
            valid_logits = task_logits[task_mask]
            valid_labels = task_labels[task_mask]

            loss = F.cross_entropy(valid_logits, valid_labels)
            task_losses[task_name] = loss * loss_weight
            task_details[task_name] = {
                "loss": float(loss.item()),
                "weighted_loss": float((loss * loss_weight).item()),
                "valid_samples": int(task_mask.sum().item()),
            }

        # Add task losses
        for loss in task_losses.values():
            total_loss = total_loss + loss

        # SupCon loss
        supcon_details = {}
        if self.supcon_loss is not None and contrastive_features is not None and supcon_labels is not None:
            supcon_loss_val, supcon_details = self.supcon_loss(
                contrastive_features, supcon_labels, supcon_mask
            )
            total_loss = total_loss + self.lambda_supcon * supcon_loss_val
            supcon_details["weighted_loss"] = float((self.lambda_supcon * supcon_loss_val).item())

        details = {
            "task_losses": task_losses,
            "task_details": task_details,
            "supcon": supcon_details,
            "lambda_supcon": self.lambda_supcon,
            "lambda_reg": self.lambda_reg,
        }

        return total_loss, details
