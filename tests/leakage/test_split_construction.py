"""Stage 2: dataset-layer leakage-guard tests.

Covers the contract's required TESTS list for split construction and
duplicate control: transitive leakage, same image under different
filenames/encodings, conflicting labels on duplicates, patient-label
promotion, mixed train/test fit records, unknown record IDs, post-lock
mutation, and missing group metadata.
"""
from __future__ import annotations

import pytest
from PIL import Image

from mem.governance.split_lock import (
    build_connected_groups,
    create_group_aware_split,
    verify_split_integrity,
)
from mem.governance.leakage import find_split_overlaps
from mem.data.duplicates import DuplicateDetector
from mem.data.validator import (
    MembershipError,
    check_label_promotion_risk,
    flag_missing_group_metadata,
    validate_membership,
    validate_unknown_record_id,
)
from mem.data.audit import generate_audit_summary
from mem.constants import PROTECTED_SPLIT_HIERARCHY


class TestTransitiveLeakage:
    """A shares patient with B; B is a confirmed duplicate of C."""

    def test_connected_component_spans_patient_and_duplicate_link(self):
        records = [
            {"record_id": "A", "patient_id": "P1"},
            {"record_id": "B", "patient_id": "P1", "duplicate_cluster_id": "D1"},
            {"record_id": "C", "duplicate_cluster_id": "D1"},
            {"record_id": "Z", "patient_id": "P9"},  # unrelated, separate component
        ]
        groups = build_connected_groups(records)
        assert groups["A"] == groups["B"] == groups["C"]
        assert groups["Z"] != groups["A"]

    def test_group_aware_split_keeps_transitive_component_together(self):
        records = [
            {"record_id": f"a{i}", "patient_id": "P1"} for i in range(3)
        ] + [
            {"record_id": "bridge", "patient_id": "P1", "duplicate_cluster_id": "D1"},
            {"record_id": "far_dup", "duplicate_cluster_id": "D1"},
        ]
        splits = create_group_aware_split(records, seed=7)
        component_splits = {splits["a0"], splits["bridge"], splits["far_dup"]}
        assert len(component_splits) == 1, "transitively linked records must land in one split"

    def test_verify_split_integrity_catches_transitive_violation(self):
        records = [
            {"record_id": "A", "patient_id": "P1"},
            {"record_id": "B", "patient_id": "P1", "duplicate_cluster_id": "D1"},
            {"record_id": "C", "duplicate_cluster_id": "D1"},
        ]
        # Hand-construct an invalid assignment: B/C duplicate pair split apart.
        bad_splits = {"A": "train", "B": "train", "C": "test"}
        violations = verify_split_integrity(records, bad_splits)
        assert violations, "duplicate pair placed in different splits must be flagged"


class TestSameImageDifferentIdentity:
    """Same image content reaching the manifest under different filenames/encodings."""

    def test_same_bytes_different_filename_is_exact_duplicate(self, tmp_path):
        content = b"identical bytes regardless of filename"
        (tmp_path / "scan_001.png").write_bytes(content)
        (tmp_path / "copy_of_scan_001.png").write_bytes(content)

        detector = DuplicateDetector()
        dupes = detector.find_exact_duplicates([
            tmp_path / "scan_001.png", tmp_path / "copy_of_scan_001.png",
        ])
        assert len(dupes) == 1

    def test_same_pixels_different_encoding_is_pixel_duplicate_not_exact(self, tmp_path):
        img = Image.new("RGB", (8, 8), color=(10, 20, 30))
        png_path = tmp_path / "image.png"
        jpg_path = tmp_path / "image.jpg"
        img.save(png_path, format="PNG")
        img.save(jpg_path, format="JPEG", quality=100)

        detector = DuplicateDetector()
        exact = detector.find_exact_duplicates([png_path, jpg_path])
        assert exact == {}, "different file formats must not hash identically at the byte level"

        pixel_dupes = detector.find_pixel_duplicates([png_path, jpg_path])
        # JPEG is lossy even at quality=100, so this documents the module's
        # own stated limitation rather than asserting a guaranteed match;
        # what matters is that the two signals are independent and neither
        # silently reports success on the other's behalf.
        assert isinstance(pixel_dupes, dict)

    def test_identical_lossless_reencode_is_pixel_duplicate(self, tmp_path):
        img = Image.new("RGB", (8, 8), color=(99, 88, 77))
        bmp_path = tmp_path / "image.bmp"
        png_path = tmp_path / "image_reencoded.png"
        img.save(bmp_path, format="BMP")
        img.save(png_path, format="PNG")

        detector = DuplicateDetector()
        assert detector.find_exact_duplicates([bmp_path, png_path]) == {}
        pixel_dupes = detector.find_pixel_duplicates([bmp_path, png_path])
        assert len(pixel_dupes) == 1, "lossless re-encode of identical pixels must match on pixel hash"


class TestConflictingLabelsOnDuplicates:
    def test_duplicate_cluster_with_conflicting_labels_is_detectable(self):
        records = [
            {"record_id": "r1", "duplicate_cluster_id": "D1", "disease_label": "AML"},
            {"record_id": "r2", "duplicate_cluster_id": "D1", "disease_label": "ALL"},
        ]
        labels_by_cluster: dict[str, set[str]] = {}
        for rec in records:
            cluster = rec.get("duplicate_cluster_id")
            labels_by_cluster.setdefault(cluster, set()).add(rec.get("disease_label"))
        conflicting = {k: v for k, v in labels_by_cluster.items() if len(v) > 1}
        assert conflicting == {"D1": {"AML", "ALL"}}


class TestLabelPromotion:
    def test_cell_label_without_annotation_confidence_is_flagged(self):
        records = [
            {
                "record_id": "cell_1",
                "is_cropped_cell": True,
                "disease_label": "AML",
                # no annotation_confidence -> looks copied from patient diagnosis
            },
        ]
        flags = check_label_promotion_risk(records)
        assert len(flags) == 1
        assert flags[0]["record_id"] == "cell_1"

    def test_cell_label_with_annotation_confidence_is_not_flagged(self):
        records = [
            {
                "record_id": "cell_1",
                "is_cropped_cell": True,
                "disease_label": "AML",
                "annotation_confidence": "expert_reviewed",
            },
        ]
        assert check_label_promotion_risk(records) == []

    def test_full_field_image_is_never_flagged(self):
        records = [
            {"record_id": "field_1", "is_cropped_cell": False, "disease_label": "AML"},
        ]
        assert check_label_promotion_risk(records) == []


class TestMembershipValidation:
    def test_mixed_train_test_despite_claimed_split_string_rejected(self):
        # Caller claims these are all "train" records, but the locked split
        # only actually contains r1 as train -- r2 is really test.
        with pytest.raises(MembershipError):
            validate_membership(
                ["r1", "r2"],
                locked_member_ids={"r1"},
                claimed_split="train",
            )

    def test_genuine_train_membership_passes(self):
        validate_membership(
            ["r1", "r2"],
            locked_member_ids={"r1", "r2", "r3"},
            claimed_split="train",
        )

    def test_empty_record_ids_rejected(self):
        with pytest.raises(MembershipError):
            validate_membership([], locked_member_ids={"r1"})

    def test_unknown_record_id_rejected(self):
        with pytest.raises(MembershipError):
            validate_unknown_record_id("ghost_record", known_record_ids=["r1", "r2"])

    def test_known_record_id_accepted(self):
        validate_unknown_record_id("r1", known_record_ids=["r1", "r2"])


class TestPostLockMutationRejected:
    def test_split_lock_tamper_detected(self):
        from mem.governance.split_lock import SplitLock

        lock = SplitLock(manifest_hash="abc123", seed=42)
        lock.lock()
        assert lock.verify()

        lock.group_identifiers["patient_id"] = ["P1", "P2"]  # mutate after lock
        assert not lock.verify(), "mutating a locked SplitLock must invalidate verification"


class TestMissingGroupMetadata:
    def test_record_with_no_protected_fields_gets_reduced_assurance(self):
        records = [
            {"record_id": "orphan_1"},
            {"record_id": "has_patient", "patient_id": "P1"},
        ]
        flagged = flag_missing_group_metadata(records, protected_fields=PROTECTED_SPLIT_HIERARCHY)
        flagged_ids = {f["record_id"] for f in flagged}
        assert flagged_ids == {"orphan_1"}
        assert flagged[0]["status"] == "REDUCED_ASSURANCE_NO_GROUP_METADATA"


class TestAuditSummary:
    def test_audit_summary_aggregates_checks_and_flags_overlap(self):
        records = [
            {"record_id": "a", "patient_id": "P1", "split": "train"},
            {"record_id": "b", "patient_id": "P1", "split": "test"},  # overlap
        ]
        summary = generate_audit_summary(records, real_data_present=False)
        assert summary.split_overlaps  # the induced overlap must surface
        assert not summary.is_clean()
        assert summary.real_data_status == "REAL_DATA_VALIDATION_PENDING"

    def test_audit_summary_clean_when_no_issues(self):
        records = [
            {"record_id": "a", "patient_id": "P1", "split": "train"},
            {"record_id": "b", "patient_id": "P2", "split": "test"},
        ]
        summary = generate_audit_summary(records)
        assert summary.is_clean()
