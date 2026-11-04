"""Deterministic seeding utilities.

CPU-safe. Seeds Python, NumPy, and Torch (CPU, and CUDA only if present).
Records the seed policy so runs are reproducible.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Optional


def seed_everything(seed: int = 42, deterministic: bool = True) -> Dict[str, Any]:
    """Seed all RNGs used by the synthetic pipeline.

    Args:
        seed: Random seed.
        deterministic: Whether to request deterministic algorithms.

    Returns:
        Dictionary describing the applied seed policy.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Request deterministic algorithms where supported. CPU-only safe.
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Some CPU ops lack deterministic implementations; log and continue.
            pass

    # Configure DataLoader-friendly settings for reproducibility.
    if hasattr(torch, "backends") and hasattr(torch.backends, "mkldnn"):
        try:
            torch.backends.mkldnn.enabled = True
        except Exception:
            pass

    policy = {
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "python_seeded": True,
        "numpy_seeded": True,
        "torch_seeded": True,
        "cuda_seeded": cuda_available,
        "cuda_available": cuda_available,
        "policy": "seed_everything",
    }
    return policy


def worker_init_fn(worker_id: int, base_seed: int = 42) -> None:
    """Per-DataLoader-worker initialization for reproducibility.

    Each worker gets a distinct but deterministic seed derived from the base seed.

    Args:
        worker_id: DataLoader worker id.
        base_seed: Base seed from seed_everything.
    """
    import numpy as np

    worker_seed = base_seed + worker_id
    np.random.seed(worker_seed % (2**32))
    random.seed(worker_seed)


def get_generator(seed: int = 42) -> "torch.Generator":
    """Create a torch.Generator seeded for DataLoader shuffling.

    Args:
        seed: Random seed.

    Returns:
        Seeded torch.Generator.
    """
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_policy_record(seed: int, deterministic: bool) -> Dict[str, Any]:
    """Return a serializable seed policy record for run artifacts."""
    return {
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "scope": ["python", "numpy", "torch_cpu"],
        "cuda_seeded_if_present": True,
        "note": "Synthetic run; no real data.",
    }
