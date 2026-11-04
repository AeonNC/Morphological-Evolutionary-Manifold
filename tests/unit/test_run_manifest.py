"""Unit tests for RunManifest."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mem.governance.run_manifest import RunManifest, create_run_id, get_environment_info


class TestRunManifest:
    """Test RunManifest functionality."""

    def test_create_run_manifest(self):
        """Test creating a run manifest."""
        manifest = RunManifest(
            run_id="test_run_001",
            stage="stage_4a7_synthetic",
            mode="smoke",
            status="pending",
            seed=42,
            device="cpu",
        )
        assert manifest.run_id == "test_run_001"
        assert manifest.status == "pending"

    def test_manifest_to_json(self, tmp_path):
        """Test manifest JSON serialization."""
        manifest = RunManifest(
            run_id="test_run_001",
            stage="stage_4a7_synthetic",
            mode="smoke",
            status="running",
            seed=42,
        )
        path = tmp_path / "manifest.json"
        manifest.save(path)

        assert path.exists()
        loaded = RunManifest.load(path)
        assert loaded.run_id == "test_run_001"
        assert loaded.status == "running"

    def test_create_run_id_unique(self):
        """Test run ID creation is unique."""
        id1 = create_run_id()
        id2 = create_run_id()
        assert id1 != id2
        assert id1.startswith("run_")

    def test_get_environment_info(self):
        """Test environment info capture."""
        info = get_environment_info()
        assert "python_version" in info
        assert "torch_version" in info
        assert "platform" in info

    def test_manifest_hash(self):
        """Test manifest hash computation."""
        manifest = RunManifest(run_id="test_001", stage="test")
        hash1 = manifest.compute_hash()
        hash2 = manifest.compute_hash()
        assert hash1 == hash2
        assert len(hash1) == 16
