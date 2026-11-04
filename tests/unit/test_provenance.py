"""Unit tests for provenance tracking."""
from __future__ import annotations

from pathlib import Path

from mem.governance.provenance import (
    RunManifest,
    DatasetFingerprint,
    SplitLock,
    ArtifactRegistry,
    ChangeRequest,
    create_run_id,
    get_git_commit,
    get_package_versions,
)


class TestRunManifest:
    """Test run manifest."""

    def test_create_run_manifest(self):
        """Test creating a run manifest."""
        manifest = RunManifest(
            run_id="test_run",
            command="python -m mem.cli test",
            seed=42,
        )
        assert manifest.run_id == "test_run"
        assert manifest.seed == 42
        assert manifest.degraded is False

    def test_run_manifest_to_json(self):
        """Test run manifest JSON serialization."""
        manifest = RunManifest(run_id="test_run", seed=42)
        json_str = manifest.to_json()
        assert '"run_id": "test_run"' in json_str
        assert '"seed": 42' in json_str

    def test_run_manifest_save(self, tmp_path):
        """Test saving run manifest."""
        manifest = RunManifest(run_id="test_run", seed=42)
        output_file = tmp_path / "run_manifest.json"
        manifest.save(output_file)
        assert output_file.exists()


class TestDatasetFingerprint:
    """Test dataset fingerprint."""

    def test_compute_fingerprint(self, tmp_path):
        """Test computing dataset fingerprint."""
        # Create test files
        (tmp_path / "file1.txt").write_text("content1")
        (tmp_path / "file2.txt").write_text("content2")

        fingerprint = DatasetFingerprint(dataset_name="test")
        fingerprint.compute(tmp_path)

        assert fingerprint.file_count == 2
        assert fingerprint.total_bytes > 0
        assert len(fingerprint.sha256) == 64

    def test_fingerprint_changes_with_content(self, tmp_path):
        """Test that fingerprint changes when content changes."""
        (tmp_path / "file.txt").write_text("content1")
        fp1 = DatasetFingerprint(dataset_name="test")
        fp1.compute(tmp_path)

        (tmp_path / "file.txt").write_text("content2")
        fp2 = DatasetFingerprint(dataset_name="test")
        fp2.compute(tmp_path)

        assert fp1.sha256 != fp2.sha256


class TestSplitLock:
    """Test split lock."""

    def test_create_split_lock(self):
        """Test creating a split lock."""
        lock = SplitLock(
            manifest_hash="abc123",
            seed=42,
        )
        assert lock.lock_status == "UNLOCKED"

    def test_lock_and_verify(self):
        """Test locking and verifying a split lock."""
        lock = SplitLock(manifest_hash="abc123", seed=42)
        lock.lock()
        assert lock.lock_status == "LOCKED"
        assert lock.verify()

    def test_tampered_lock_fails_verification(self):
        """Test that tampered lock fails verification."""
        lock = SplitLock(manifest_hash="abc123", seed=42)
        lock.lock()
        # Tamper with the lock
        lock.manifest_hash = "tampered"
        assert not lock.verify()


class TestArtifactRegistry:
    """Test artifact registry."""

    def test_register_artifact(self, tmp_path):
        """Test registering an artifact."""
        test_file = tmp_path / "artifact.txt"
        test_file.write_text("content")

        registry = ArtifactRegistry()
        hash_val = registry.register("test_artifact", test_file)

        assert len(hash_val) == 64
        assert "test_artifact" in registry.artifacts

    def test_verify_artifact(self, tmp_path):
        """Test verifying an artifact."""
        test_file = tmp_path / "artifact.txt"
        test_file.write_text("content")

        registry = ArtifactRegistry()
        registry.register("test_artifact", test_file)

        assert registry.verify("test_artifact", test_file)

        # Modify file
        test_file.write_text("modified")
        assert not registry.verify("test_artifact", test_file)


class TestChangeRequest:
    """Test change request."""

    def test_create_change_request(self):
        """Test creating a change request."""
        cr = ChangeRequest(
            change_request_id="CR-2026-001",
            title="Test change",
            reason="Testing",
        )
        assert cr.change_request_id == "CR-2026-001"
        assert cr.status == "DRAFT"


class TestProvenanceUtils:
    """Test provenance utility functions."""

    def test_create_run_id(self):
        """Test run ID creation."""
        run_id = create_run_id()
        assert run_id.startswith("run_")
        assert len(run_id) > 20

    def test_get_git_commit(self):
        """Test git commit retrieval."""
        commit = get_git_commit()
        assert isinstance(commit, str)

    def test_get_package_versions(self):
        """Test package version retrieval."""
        versions = get_package_versions()
        assert isinstance(versions, dict)
        assert "python" in versions or len(versions) > 0
