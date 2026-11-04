"""Unit tests for reproducibility utilities."""
from __future__ import annotations

import random

import pytest

from mem.utils.reproducibility import set_seed, get_seed, deterministic_mode


class TestReproducibility:
    """Test reproducibility utilities."""

    def test_set_seed_reproducible(self):
        """Test that set_seed produces reproducible results."""
        set_seed(42)
        val1 = random.random()
        set_seed(42)
        val2 = random.random()
        assert val1 == val2

    def test_get_seed(self):
        """Test get_seed returns the set seed."""
        set_seed(123)
        assert get_seed() == 123

    def test_deterministic_mode(self):
        """Test deterministic mode toggle."""
        deterministic_mode(True)
        # Should not raise
        deterministic_mode(False)
        # Should not raise

    def test_set_seed_numpy(self):
        """Test that set_seed works with numpy."""
        try:
            import numpy as np
            set_seed(42)
            val1 = np.random.rand()
            set_seed(42)
            val2 = np.random.rand()
            assert val1 == val2
        except ImportError:
            pytest.skip("numpy not installed")

    def test_set_seed_torch(self):
        """Test that set_seed works with torch."""
        try:
            import torch
            set_seed(42)
            val1 = torch.rand(1).item()
            set_seed(42)
            val2 = torch.rand(1).item()
            assert val1 == val2
        except ImportError:
            pytest.skip("torch not installed")
