"""Red-team tests for data governance (Stage 1)."""
from __future__ import annotations

from pathlib import Path

import pytest

from mem.data.source_metadata import SourceMetadata, validate_source_metadata
from mem.data.manifest import ManifestBuilder, ManifestRecord
from mem.data.fingerprint import DatasetFingerprint, compute_dataset_fingerprint
from mem.data.duplicates import DuplicateDetector
from mem.data.adapters import get_adapter, list_adapters
from mem.governance.split_lock import create_group_aware_split, verify_split_integrity
from mem.governance.leakage import audit_protected_group_overlap


class TestSourceMetadata:
    """Test source metadata validation."""

    def test_valid_metadata(self):
        """Test valid source metadata."""
        metadata = SourceMetadata(
            dataset_name="TestDataset",
            dataset_version="1.0",
            official_source_url="https://example.com",
            source_verification_status="VERIFIED",
            download_date="2026-10-06",
            license="MIT",
            access_requirements="Public",
            redistribution_terms="TBD",
            citation_requirement="Cite original paper",
            approval_status="APPROVED",
        )
        errors = validate_source_metadata(metadata)
        assert len(errors) == 0

    def test_unverified_source_fails(self):
        """Test that unverified source fails validation."""
        metadata = SourceMetadata(
            dataset_name="TestDataset",
            dataset_version="1.0",
            official_source_url="https://example.com",
            source_verification_status="PENDING",
            download_date="2026-10-06",
            license="MIT",
            access_requirements="Public",
            redistribution_terms="TBD",
            citation_requirement="Cite original paper",
            approval_status="PENDING",
        )
        errors = validate_source_metadata(metadata)
        assert len(errors) > 0
        assert any("VERIFIED" in e for e in errors)

    def test_missing_license_fails(self):
        """Test that missing license fails validation."""
        metadata = SourceMetadata(
            dataset_name="TestDataset",
            dataset_version="1.0",
            official_source_url="https://example.com",
            source_verification_status="VERIFIED",
            download_date="2026-10-06",
            license="",
            access_requirements="Public",
            redistribution_terms="TBD",
            citation_requirement="Cite original paper",
            approval_status="APPROVED",
        )
        errors = validate_source_metadata(metadata)
        assert any("license" in e for e in errors)

    def test_count_mismatch_fails(self):
        """Test that count mismatch fails validation."""
        metadata = SourceMetadata(
            dataset_name="TestDataset",
            dataset_version="1.0",
            official_source_url="https://example.com",
            source_verification_status="VERIFIED",
            download_date="2026-10-06",
            license="MIT",
            access_requirements="Public",
            redistribution_terms="TBD",
            citation_requirement="Cite original paper",
            approval_status="APPROVED",
            expected_image_count=100,
            observed_image_count=99,
        )
        errors = validate_source_metadata(metadata)
        assert any("image count mismatch" in e for e in errors)


class TestManifestBuilder:
    """Test manifest builder."""

    def test_create_manifest(self):
        """Test creating a manifest."""
        builder = ManifestBuilder()
        record = ManifestRecord(
            record_id="test_001",
            dataset_name="TestDataset",
            dataset_version="1.0",
            image_path="data/test.png",
        )
        builder.add_record(record)
        assert len(builder.records) == 1

    def test_manifest_validation(self):
        """Test manifest validation."""
        builder = ManifestBuilder()
        record = ManifestRecord(
            record_id="test_001",
            dataset_name="TestDataset",
            dataset_version="1.0",
            image_path="data/test.png",
        )
        builder.add_record(record)
        errors = builder.validate()
        assert len(errors) == 0

    def test_manifest_summary(self):
        """Test manifest summary."""
        builder = ManifestBuilder()
        record = ManifestRecord(
            record_id="test_001",
            dataset_name="TestDataset",
            dataset_version="1.0",
            image_path="data/test.png",
            disease_label="AML",
        )
        builder.add_record(record)
        summary = builder.get_summary()
        assert summary["total_records"] == 1


class TestDatasetFingerprint:
    """Test dataset fingerprinting."""

    def test_compute_fingerprint(self, tmp_path):
        """Test computing dataset fingerprint."""
        (tmp_path / "file1.txt").write_text("content1")
        (tmp_path / "file2.txt").write_text("content2")

        fingerprint = compute_dataset_fingerprint("test", "1.0", tmp_path)
        assert fingerprint.file_count == 2
        assert len(fingerprint.sha256) == 64

    def test_fingerprint_verification(self, tmp_path):
        """Test fingerprint verification."""
        (tmp_path / "file.txt").write_text("content")
        fingerprint = compute_dataset_fingerprint("test", "1.0", tmp_path)
        assert fingerprint.verify(tmp_path)

        # Modify file
        (tmp_path / "file.txt").write_text("modified")
        assert not fingerprint.verify(tmp_path)


class TestDuplicateDetector:
    """Test duplicate detection."""

    def test_exact_duplicates(self, tmp_path):
        """Test exact duplicate detection."""
        # Create duplicate files
        (tmp_path / "file1.txt").write_text("same content")
        (tmp_path / "file2.txt").write_text("same content")

        detector = DuplicateDetector()
        duplicates = detector.find_exact_duplicates([tmp_path / "file1.txt", tmp_path / "file2.txt"])
        assert len(duplicates) == 1

    def test_no_duplicates(self, tmp_path):
        """Test no duplicates."""
        (tmp_path / "file1.txt").write_text("content1")
        (tmp_path / "file2.txt").write_text("content2")

        detector = DuplicateDetector()
        duplicates = detector.find_exact_duplicates([tmp_path / "file1.txt", tmp_path / "file2.txt"])
        assert len(duplicates) == 0


class TestDatasetAdapters:
    """Test dataset adapters."""

    def test_list_adapters(self):
        """Test listing available adapters."""
        adapters = list_adapters()
        assert "txl_pbc" in adapters
        assert "wbcatt" in adapters
        assert "aml_lmu" in adapters
        assert "cnmc" in adapters

    def test_get_adapter(self, tmp_path):
        """Test getting an adapter."""
        from mem.data.source_metadata import TXL_PBC_METADATA, SourceMetadata
        metadata = SourceMetadata(**TXL_PBC_METADATA)
        adapter = get_adapter("txl_pbc", tmp_path, metadata)
        assert adapter is not None

    def test_unknown_adapter_fails(self):
        """Test that unknown adapter raises error."""
        with pytest.raises(ValueError):
            get_adapter("unknown", Path("."), None)


class TestSplitLock:
    """Test split lock functionality."""

    def test_create_split(self):
        """Test creating a group-aware split."""
        records = [
            {"record_id": "r1", "patient_id": "P1", "disease_label": "AML"},
            {"record_id": "r2", "patient_id": "P2", "disease_label": "ALL"},
            {"record_id": "r3", "patient_id": "P3", "disease_label": "AML"},
        ]
        splits = create_group_aware_split(records, seed=42)
        assert len(splits) == 3
        assert all(s in ["train", "val", "test"] for s in splits.values())

    def test_split_integrity(self):
        """Test split integrity verification."""
        records = [
            {"record_id": "r1", "patient_id": "P1"},
            {"record_id": "r2", "patient_id": "P2"},
        ]
        splits = {"r1": "train", "r2": "test"}
        violations = verify_split_integrity(records, splits)
        assert len(violations) == 0

    def test_split_integrity_violation(self):
        """Test split integrity violation detection."""
        records = [
            {"record_id": "r1", "patient_id": "P1"},
            {"record_id": "r2", "patient_id": "P1"},  # Same patient
        ]
        splits = {"r1": "train", "r2": "test"}  # Different splits
        violations = verify_split_integrity(records, splits)
        assert len(violations) > 0


class TestLeakageAudit:
    """Test leakage audit."""

    def test_no_leakage(self, tmp_path):
        """Test no leakage."""
        records = [
            {"record_id": "r1", "patient_id": "P1", "split": "train"},
            {"record_id": "r2", "patient_id": "P2", "split": "test"},
        ]
        overlaps = audit_protected_group_overlap(records, tmp_path)
        assert len(overlaps) == 0

    def test_patient_leakage_detected(self, tmp_path):
        """Test patient leakage detection."""
        records = [
            {"record_id": "r1", "patient_id": "P1", "split": "train"},
            {"record_id": "r2", "patient_id": "P1", "split": "test"},
        ]
        with pytest.raises(SystemExit):
            audit_protected_group_overlap(records, tmp_path)
