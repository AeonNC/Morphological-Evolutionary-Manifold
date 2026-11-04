"""Pytest configuration and fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    from mem.utils.config import Config
    return Config(
        seed=42,
        device="cpu",
        model={"backbone": "resnet50", "embedding_dim": 128},
    )


@pytest.fixture
def sample_text():
    """Sample text for claim linter testing."""
    return "This is a research-only computational framework for morphology analysis."


@pytest.fixture
def prohibited_text():
    """Sample text with prohibited claims."""
    return "The patient is MRD-positive with a genomic clone count of 5."


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Temporary output directory."""
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    return output_dir
