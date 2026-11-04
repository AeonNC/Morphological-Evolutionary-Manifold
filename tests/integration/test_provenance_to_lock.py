"""Integration tests for provenance to split lock."""
from __future__ import annotations

from pathlib import Path

from mem.governance.provenance import (
    RunManifest,
    DatasetFingerprint,
    SplitLock,
    ArtifactRegistry,
)


class TestProvenanceToLock:
    """Test provenance to split lock integration."""

    def test_create_run_manifest(self, tmp_path):
        """Test creating a run manifest."""
        manifest = RunManifest(
            run_id="test_run",
            command="python -m mem.cli test",
            seed=42,
        )
        output_file = tmp_path / "run_manifest.json"
        manifest.save(output_file)
        assert output_file.exists()

    def test_create_dataset_fingerprint(self, tmp_path):
        """Test creating a dataset fingerprint."""
        # Create test files
        (tmp_path / "file1.txt").write_text("content1")
        (tmp_path / "file2.txt").write_text("content2")

        fingerprint = DatasetFingerprint(dataset_name="test")
        fingerprint.compute(tmp_path)

        assert fingerprint.file_count == 2
        assert len(fingerprint.sha256) == 64

    def test_create_split_lock(self):
        """Test creating a split lock."""
        lock = SplitLock(
            manifest_hash="abc123",
            seed=42,
        )
        lock.lock()
        assert lock.lock_status == "LOCKED"
        assert lock.verify()

    def test_tampered_split_lock_fails(self):
        """Test that tampered split lock fails verification."""
        lock = SplitLock(manifest_hash="abc123", seed=42)
        lock.lock()
        lock.manifest_hash = "tampered"
        assert not lock.verify()

    def test_artifact_registry(self, tmp_path):
        """Test artifact registry."""
        test_file = tmp_path / "artifact.txt"
        test_file.write_text("content")

        registry = ArtifactRegistry()
        registry.register("test_artifact", test_file)

        assert registry.verify("test_artifact", test_file)

        # Modify file
        test_file.write_text("modified")
        assert not registry.verify("test_artifact", test_file)

    def test_full_provenance_chain(self, tmp_path):
        """Test full provenance chain from manifest to lock."""
        # Create run manifest
        manifest = RunManifest(
            run_id="test_run",
            command="python -m mem.cli test",
            seed=42,
        )

        # Create dataset fingerprint
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "file.txt").write_text("content")
        fingerprint = DatasetFingerprint(dataset_name="test")
        fingerprint.compute(data_dir)

        # Create split lock
        lock = SplitLock(
            manifest_hash="abc123",
            dataset_fingerprints={"test": fingerprint.sha256},
            seed=42,
        )
        lock.lock()

        # Verify chain
        assert lock.verify()
        assert lock.manifest_hash == "abc123"
        assert lock.dataset_fingerprints["test"] == fingerprint.sha256
