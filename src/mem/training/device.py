"""Device capability detection and AMP policy.

CPU-safe, GPU-ready. Never falsely reports AMP as active on CPU.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


@dataclass
class DeviceCapabilities:
    """Device capability report."""
    torch_available: bool = True
    cuda_available: bool = False
    device_selected: str = "cpu"
    gpu_name: Optional[str] = None
    gpu_vram_gb: Optional[float] = None
    amp_requested: bool = True
    amp_enabled: bool = False
    amp_reason: str = ""
    recommended_runtime_mode: str = "smoke"
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def detect_device_capabilities(amp_requested: bool = True) -> DeviceCapabilities:
    """Detect device capabilities and determine AMP policy.

    Args:
        amp_requested: Whether AMP was requested in config.

    Returns:
        DeviceCapabilities report.
    """
    cuda_available = torch.cuda.is_available()
    device_selected = "cuda" if cuda_available else "cpu"

    gpu_name = None
    gpu_vram_gb = None
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    # AMP policy: only on CUDA
    amp_enabled = amp_requested and cuda_available
    amp_reason = ""
    if amp_requested and not cuda_available:
        amp_reason = "CUDA unavailable; AMP disabled safely"
    elif amp_requested and cuda_available:
        amp_reason = "AMP enabled on CUDA device"

    # Recommended runtime mode
    if cuda_available:
        recommended_mode = "colab_free"
    else:
        recommended_mode = "smoke"

    warnings = []
    if not cuda_available:
        warnings.append("No CUDA GPU available; running in CPU-only mode")

    return DeviceCapabilities(
        torch_available=True,
        cuda_available=cuda_available,
        device_selected=device_selected,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        amp_requested=amp_requested,
        amp_enabled=amp_enabled,
        amp_reason=amp_reason,
        recommended_runtime_mode=recommended_mode,
        warnings=warnings,
    )


def gpu_readiness_preflight(
    model_parameter_count: int,
    input_size: int,
    batch_size: int,
    gradient_accumulation_steps: int = 1,
    precision: str = "fp32",
) -> Dict[str, Any]:
    """GPU readiness preflight check.

    Args:
        model_parameter_count: Number of model parameters.
        input_size: Input image size.
        batch_size: Batch size.
        gradient_accumulation_steps: Gradient accumulation steps.
        precision: Precision setting.

    Returns:
        Preflight report dictionary.
    """
    # Estimate memory requirements (rough guidance, not guarantees)
    # Model weights
    if precision == "fp16" or precision == "bf16":
        bytes_per_param = 2
    else:
        bytes_per_param = 4

    model_memory_gb = (model_parameter_count * bytes_per_param) / 1e9

    # Activations (rough estimate)
    activation_memory_gb = (batch_size * 3 * input_size * input_size * 4) / 1e9 * 10

    # Gradients
    gradient_memory_gb = model_memory_gb

    # Optimizer states (AdamW = 2x model)
    optimizer_memory_gb = model_memory_gb * 2

    total_estimate_gb = model_memory_gb + activation_memory_gb + gradient_memory_gb + optimizer_memory_gb

    # Effective batch size
    effective_batch_size = batch_size * gradient_accumulation_steps

    return {
        "model_parameter_count": model_parameter_count,
        "model_memory_gb": round(model_memory_gb, 2),
        "activation_memory_gb": round(activation_memory_gb, 2),
        "gradient_memory_gb": round(gradient_memory_gb, 2),
        "optimizer_memory_gb": round(optimizer_memory_gb, 2),
        "total_estimate_gb": round(total_estimate_gb, 2),
        "effective_batch_size": effective_batch_size,
        "precision": precision,
        "note": "Estimates are rough guidance, not guarantees. Actual usage varies by implementation.",
    }


def check_output_writability(output_dir: Path) -> Dict[str, Any]:
    """Check if output directory is writable.

    Args:
        output_dir: Output directory path.

    Returns:
        Writability report.
    """
    output_dir = Path(output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        test_file = output_dir / ".write_test"
        test_file.write_text("test")
        test_file.unlink()
        return {"writable": True, "path": str(output_dir)}
    except Exception as e:
        return {"writable": False, "path": str(output_dir), "error": str(e)}
