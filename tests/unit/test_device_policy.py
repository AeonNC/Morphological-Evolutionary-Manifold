"""Unit tests for device policy and GPU readiness."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.training.device import (
    detect_device_capabilities,
    gpu_readiness_preflight,
    check_output_writability,
)


class TestDevicePolicy:
    """Test device policy."""

    def test_cpu_capabilities(self):
        """Test CPU device capabilities."""
        caps = detect_device_capabilities(amp_requested=True)
        assert caps.torch_available is True
        assert caps.cuda_available is False
        assert caps.device_selected == "cpu"
        assert caps.amp_enabled is False
        assert "CUDA unavailable" in caps.amp_reason

    def test_amp_disabled_on_cpu(self):
        """Test AMP is disabled on CPU."""
        caps = detect_device_capabilities(amp_requested=True)
        assert caps.amp_enabled is False
        assert caps.amp_requested is True

    def test_amp_not_requested(self):
        """Test AMP not requested."""
        caps = detect_device_capabilities(amp_requested=False)
        assert caps.amp_enabled is False
        assert caps.amp_requested is False

    def test_recommended_mode_cpu(self):
        """Test recommended mode is smoke on CPU."""
        caps = detect_device_capabilities()
        assert caps.recommended_runtime_mode == "smoke"

    def test_gpu_readiness_preflight(self):
        """Test GPU readiness preflight."""
        report = gpu_readiness_preflight(
            model_parameter_count=10_000_000,
            input_size=224,
            batch_size=8,
            gradient_accumulation_steps=2,
            precision="fp32",
        )
        assert report["model_parameter_count"] == 10_000_000
        assert report["effective_batch_size"] == 16
        assert report["total_estimate_gb"] > 0

    def test_output_writability(self, tmp_path):
        """Test output writability check."""
        result = check_output_writability(tmp_path)
        assert result["writable"] is True

    def test_to_dict(self):
        """Test to_dict method."""
        caps = detect_device_capabilities()
        d = caps.to_dict()
        assert "torch_available" in d
        assert "cuda_available" in d
        assert "device_selected" in d
