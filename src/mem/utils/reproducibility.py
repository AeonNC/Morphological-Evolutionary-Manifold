"""Reproducibility: deterministic mode and seed management."""
from __future__ import annotations

import os
import random
from typing import Optional


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value.
        deterministic: If True, enable deterministic mode (may be slower).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def get_seed() -> int:
    """Get current random seed from environment."""
    return int(os.environ.get("PYTHONHASHSEED", "42"))


def deterministic_mode(enabled: bool = True) -> None:
    """Enable or disable deterministic mode.

    Args:
        enabled: If True, enable deterministic mode.
    """
    try:
        import torch
        if enabled:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.use_deterministic_algorithms(False)
    except ImportError:
        pass
