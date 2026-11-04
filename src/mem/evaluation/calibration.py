"""Temperature scaling calibration with validation-only fit guard."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class CalibrationFitGuard:
    """Guard that enforces validation-only fitting for calibration."""

    def __init__(self) -> None:
        self._is_fitted = False
        self._fit_split: Optional[str] = None

    def validate_fit_split(self, split: str) -> None:
        """Validate that fit is being performed on validation data only.

        Args:
            split: The split label.

        Raises:
            ValueError: If split is not validation.
        """
        if split not in ("val", "validation"):
            raise ValueError(
                f"Calibration fit attempted on '{split}' split. Only validation split is allowed."
            )


class TemperatureScaler(nn.Module):
    """Temperature scaling for calibration.

    Fits temperature parameter on validation data only.
    """

    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))
        self.fit_guard = CalibrationFitGuard()
        self._is_fitted = False
        self._fit_split: Optional[str] = None

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, split: str = "val") -> Dict:
        """Fit temperature on validation data only.

        Args:
            logits: Model logits [B, C].
            labels: Ground truth labels [B].
            split: Split name (must be "val" or "validation").

        Returns:
            Fitting results.

        Raises:
            ValueError: If split is not validation.
        """
        # Enforce validation-only fit
        self.fit_guard.validate_fit_split(split)

        # Optimize temperature to minimize NLL
        self.temperature.data.fill_(1.0)
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(logits / self.temperature, labels)
            loss.backward()
            return loss

        optimizer.step(closure)

        self._is_fitted = True
        self._fit_split = "val"

        return {
            "temperature": float(self.temperature.item()),
            "split": "val",
            "status": "fitted",
        }

    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling.

        Args:
            logits: Model logits [B, C].

        Returns:
            Calibrated probabilities.
        """
        if not self._is_fitted:
            raise ValueError("TemperatureScaler has not been fitted yet")
        return F.softmax(logits / self.temperature, dim=-1)

    def compute_metrics(self, logits: torch.Tensor, labels: torch.Tensor) -> Dict:
        """Compute calibration metrics.

        Args:
            logits: Model logits [B, C].
            labels: Ground truth labels [B].

        Returns:
            Dictionary with ECE, Brier score, NLL.
        """
        probs = self.calibrate(logits)
        nll = F.cross_entropy(logits / self.temperature, labels).item()

        # ECE (Expected Calibration Error)
        predictions = probs.argmax(dim=1)
        confidences = probs.max(dim=1)[0]
        correct = predictions.eq(labels)

        # 10-bin ECE
        ece = 0.0
        num_bins = 10
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)
        for i in range(num_bins):
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
            if in_bin.sum() > 0:
                avg_confidence = confidences[in_bin].mean()
                avg_accuracy = correct[in_bin].float().mean()
                ece += (avg_confidence - avg_accuracy).abs() * in_bin.float().mean()

        # Brier score
        one_hot = F.one_hot(labels, num_classes=probs.size(1)).float()
        brier = ((probs - one_hot) ** 2).sum(dim=1).mean().item()

        return {
            "ece": float(ece),
            "brier_score": float(brier),
            "nll": float(nll),
        }
