"""Unit tests for calibration with fit guard."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.evaluation.calibration import TemperatureScaler


class TestTemperatureScaler:
    """Test temperature scaling calibration."""

    def test_fit_on_validation_allowed(self):
        """Fit on validation data is allowed."""
        scaler = TemperatureScaler()
        logits = torch.randn(10, 3)
        labels = torch.randint(0, 3, (10,))

        result = scaler.fit(logits, labels, split="val")
        assert result["status"] == "fitted"
        assert scaler._is_fitted

    def test_fit_on_train_rejected(self):
        """Fit on training data is rejected."""
        scaler = TemperatureScaler()
        logits = torch.randn(10, 3)
        labels = torch.randint(0, 3, (10,))

        with pytest.raises(ValueError) as exc_info:
            scaler.fit(logits, labels, split="train")
        assert "validation" in str(exc_info.value).lower()

    def test_fit_on_test_rejected(self):
        """Fit on test data is rejected."""
        scaler = TemperatureScaler()
        logits = torch.randn(10, 3)
        labels = torch.randint(0, 3, (10,))

        with pytest.raises(ValueError) as exc_info:
            scaler.fit(logits, labels, split="test")
        assert "validation" in str(exc_info.value).lower()

    def test_calibrate_before_fit_raises(self):
        """Calibrate before fit raises error."""
        scaler = TemperatureScaler()
        logits = torch.randn(10, 3)

        with pytest.raises(ValueError):
            scaler.calibrate(logits)

    def test_calibrate_output_shape(self):
        """Calibrate returns correct shape."""
        scaler = TemperatureScaler()
        logits = torch.randn(10, 3)
        labels = torch.randint(0, 3, (10,))
        scaler.fit(logits, labels, split="val")

        probs = scaler.calibrate(logits)
        assert probs.shape == (10, 3)
        # Probabilities sum to 1
        assert torch.allclose(probs.sum(dim=1), torch.ones(10), atol=1e-5)

    def test_compute_metrics(self):
        """Test calibration metrics computation."""
        scaler = TemperatureScaler()
        logits = torch.randn(10, 3)
        labels = torch.randint(0, 3, (10,))
        scaler.fit(logits, labels, split="val")

        metrics = scaler.compute_metrics(logits, labels)
        assert "ece" in metrics
        assert "brier_score" in metrics
        assert "nll" in metrics
        assert 0 <= metrics["ece"] <= 1
