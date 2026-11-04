"""Unit tests for artifact inventory."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mem.governance.artifact_inventory import ArtifactInventory, compute_file_hash, verify_artifact_paths


class TestArtifactInventory:
    """Test artifact inventory functionality."""

    def test_create_inventory(self, tmp_path):
        """Test creating artifact inventory."""
        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        inventory = ArtifactInventory(tmp_path)
        inventory.add_artifact("test.txt", "text", "test_module")

        assert len(inventory.artifacts) == 1
        assert inventory.artifacts[0].relative_path == "test.txt"

    def test_inventory_save_load(self, tmp_path):
        """Test saving and loading inventory."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        inventory = ArtifactInventory(tmp_path)
        inventory.add_artifact("test.txt", "text", "test_module")
        inventory.save(tmp_path / "inventory.json")

        assert (tmp_path / "inventory.json").exists()

        with open(tmp_path / "inventory.json") as f:
            data = json.load(f)
        assert data["artifact_count"] == 1

    def test_verify_integrity_pass(self, tmp_path):
        """Test integrity verification passes for unmodified files."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        inventory = ArtifactInventory(tmp_path)
        inventory.add_artifact("test.txt", "text", "test_module")

        results = inventory.verify_integrity()
        assert results["all_passed"] is True
        assert results["passed"] == 1
        assert results["failed"] == 0

    def test_verify_integrity_detects_modification(self, tmp_path):
        """Test integrity verification detects file modification."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        inventory = ArtifactInventory(tmp_path)
        inventory.add_artifact("test.txt", "text", "test_module")

        # Modify file
        test_file.write_text("modified content")

        results = inventory.verify_integrity()
        assert results["all_passed"] is False
        assert results["failed"] == 1

    def test_verify_integrity_detects_missing_file(self, tmp_path):
        """Test integrity verification detects missing file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        inventory = ArtifactInventory(tmp_path)
        inventory.add_artifact("test.txt", "text", "test_module")

        # Delete file
        test_file.unlink()

        results = inventory.verify_integrity()
        assert results["all_passed"] is False
        assert results["failed"] == 1

    def test_compute_file_hash(self, tmp_path):
        """Test file hash computation."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        hash1 = compute_file_hash(test_file)
        hash2 = compute_file_hash(test_file)
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA-256
