"""Stage 4 detector-subsystem tests: backend fallback policy, weights
provenance, training gate, selection-bias accounting, and metrics
methodology labeling.

All detector exercises use `MockDetector` -- no network access, no real
model weights are downloaded by any test in this file.
"""
from __future__ import annotations

import hashlib

import pytest

from mem.detection.backend import DetectorConfig, Detection, MockDetector, create_detector
from mem.detection.metrics import AP_METHODOLOGY, compute_detection_metrics
from mem.detection.selection_bias import compute_selection_bias_report
from mem.detection.training_gate import TrainingGateError, require_training_gate
from mem.data.validator import MembershipError
from mem.detection.weights_provenance import (
    ApprovedWeightsSource,
    UnauthorizedWeightsError,
    compute_file_sha256,
    verify_weights_provenance,
)


class TestNoSilentArchitectureFallback:
    def test_fallback_disabled_by_default(self):
        config = DetectorConfig()
        assert config.allow_fallback is False
        assert config.fallback_model_name is None

    def test_mismatch_is_explicit_in_model_info(self):
        detector = MockDetector(DetectorConfig(model_name="yolo11n.pt"))
        info = detector.get_model_info()
        # Mock backend's actual name always differs from the requested real-model name.
        assert info["requested_vs_actual_mismatch"] == "True"
        assert info["model_requested"] == "yolo11n.pt"


class TestMetricsMethodologyLabeling:
    def test_ap_methodology_is_explicit_and_not_coco(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0}]
        result = compute_detection_metrics(preds, gts, class_map={0: "WBC"})
        assert result["ap_methodology"] == AP_METHODOLOGY == "voc_11_point_interpolation"
        assert result["is_coco_style_ap"] is False


class TestWeightsProvenance:
    def test_approved_weights_verified(self, tmp_path):
        weights_path = tmp_path / "fake_weights.bin"
        weights_path.write_bytes(b"synthetic-weights-not-real")
        expected_hash = hashlib.sha256(b"synthetic-weights-not-real").hexdigest()
        assert compute_file_sha256(weights_path) == expected_hash

        approved = [ApprovedWeightsSource(name="test-model", sha256=expected_hash, source="unit-test-fixture")]
        match = verify_weights_provenance(weights_path, approved_sources=approved, declared_name="test-model")
        assert match.name == "test-model"

    def test_unapproved_hash_rejected(self, tmp_path):
        weights_path = tmp_path / "unknown.bin"
        weights_path.write_bytes(b"not an approved file")
        with pytest.raises(UnauthorizedWeightsError):
            verify_weights_provenance(weights_path, approved_sources=[])

    def test_name_hash_mismatch_rejected(self, tmp_path):
        weights_path = tmp_path / "weights.bin"
        weights_path.write_bytes(b"content-a")
        h = hashlib.sha256(b"content-a").hexdigest()
        approved = [ApprovedWeightsSource(name="model-a", sha256=h, source="fixture")]
        with pytest.raises(UnauthorizedWeightsError):
            verify_weights_provenance(weights_path, approved_sources=approved, declared_name="model-b")

    def test_missing_file_rejected(self, tmp_path):
        with pytest.raises(UnauthorizedWeightsError):
            verify_weights_provenance(tmp_path / "does_not_exist.bin", approved_sources=[])


class TestTrainingGate:
    def test_gate_passes_when_all_prerequisites_met(self):
        result = require_training_gate(
            ["r1", "r2"],
            locked_train_member_ids={"r1", "r2", "r3"},
            source_registry_approved=True,
            duplicate_review_completed=True,
            split_lock_present=True,
        )
        assert result.passed is True

    def test_gate_fails_without_approved_registry(self):
        with pytest.raises(TrainingGateError, match="registry"):
            require_training_gate(
                ["r1"],
                locked_train_member_ids={"r1"},
                source_registry_approved=False,
                duplicate_review_completed=True,
                split_lock_present=True,
            )

    def test_gate_fails_without_duplicate_review(self):
        with pytest.raises(TrainingGateError, match="Duplicate"):
            require_training_gate(
                ["r1"],
                locked_train_member_ids={"r1"},
                source_registry_approved=True,
                duplicate_review_completed=False,
                split_lock_present=True,
            )

    def test_gate_rejects_unverified_membership_despite_split_string(self):
        """A caller-provided split string alone cannot satisfy the gate."""
        with pytest.raises(TrainingGateError):
            require_training_gate(
                ["r1", "r_not_actually_in_train"],
                locked_train_member_ids={"r1"},
                source_registry_approved=True,
                duplicate_review_completed=True,
                split_lock_present=True,
            )

    def test_gate_reports_all_failures_not_just_first(self):
        with pytest.raises(TrainingGateError) as exc_info:
            require_training_gate(
                [],
                locked_train_member_ids=set(),
                source_registry_approved=False,
                duplicate_review_completed=False,
                split_lock_present=False,
            )
        msg = str(exc_info.value)
        assert "registry" in msg
        assert "Duplicate" in msg
        assert "split lock" in msg.lower()


class TestSelectionBias:
    def test_perfect_recall_no_missed_cells(self):
        # prediction now carries its image id: matching is same-image (see test_cross_image_prediction_does_not_match)
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9, "record_id": "r1"}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC", "record_id": "r1"}]
        report = compute_selection_bias_report(preds, gts, experiment_kind="detector_crop")
        assert report.recall == 1.0
        assert report.missed_cells == []

    def test_missed_cell_recorded_explicitly(self):
        preds = []  # detector found nothing
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC", "record_id": "r1"}]
        report = compute_selection_bias_report(preds, gts, experiment_kind="detector_crop")
        assert report.recall == 0.0
        assert len(report.missed_cells) == 1
        assert report.missed_cells[0].record_id == "r1"

    def test_ground_truth_experiment_kind_distinct_from_detector_crop(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 1.0}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC"}]
        gt_report = compute_selection_bias_report(preds, gts, experiment_kind="ground_truth")
        det_report = compute_selection_bias_report(preds, gts, experiment_kind="detector_crop")
        assert gt_report.experiment_kind == "ground_truth"
        assert det_report.experiment_kind == "detector_crop"

    def test_cross_image_prediction_does_not_match(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "record_id": "imgA"}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC", "record_id": "imgB"}]
        assert compute_selection_bias_report(preds, gts, experiment_kind="detector_crop").recall == 0.0

    def test_one_prediction_cannot_recover_two_cells(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 1, "record_id": "r"}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 1, "class_name": "RBC", "record_id": "r"},
               {"bbox_xyxy": [1, 0, 11, 10], "class_id": 1, "class_name": "RBC", "record_id": "r"}]
        rep = compute_selection_bias_report(preds, gts, experiment_kind="detector_crop")
        assert rep.total_detected == 1 and len(rep.missed_cells) == 1
        assert rep.per_class["RBC"]["recall"] == 0.5

    def test_greedy_assignment_prefers_highest_iou(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "record_id": "r"},
                 {"bbox_xyxy": [20, 0, 30, 10], "class_id": 0, "record_id": "r"}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC", "record_id": "r"},
               {"bbox_xyxy": [21, 0, 31, 10], "class_id": 0, "class_name": "WBC", "record_id": "r"}]
        assert compute_selection_bias_report(preds, gts, experiment_kind="detector_crop").recall == 1.0

    def test_class_mismatch_is_a_miss(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 1, "record_id": "r"}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC", "record_id": "r"}]
        assert compute_selection_bias_report(preds, gts, experiment_kind="detector_crop").recall == 0.0

    def test_missing_prediction_record_id_is_an_error(self):
        preds = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0}]
        gts = [{"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "class_name": "WBC", "record_id": "r1"}]
        with pytest.raises(ValueError):
            compute_selection_bias_report(preds, gts, experiment_kind="detector_crop")

    def test_no_ground_truth_is_vacuous_full_recall_not_zero_division(self):
        report = compute_selection_bias_report([], [], experiment_kind="detector_crop")
        assert report.recall == 1.0
        assert report.total_ground_truths == 0


class TestLazyBackendConstruction:
    def test_constructing_ultralytics_backend_does_not_load_model(self):
        """Constructing the backend must not touch the network or load anything."""
        from mem.detection.backend import UltralyticsYOLODetector

        detector = UltralyticsYOLODetector()
        assert detector._model_loaded is False
        assert detector._model is None

    def test_yolo_shim_construction_does_not_load_model(self):
        """`mem.detection.yolo.MEMDetector`'s compatibility shim is lazy too."""
        from mem.detection.yolo import MEMDetector

        detector = MEMDetector()
        assert detector._backend._model_loaded is False

    def test_unknown_backend_rejected(self):
        with pytest.raises(ValueError):
            create_detector(backend="not_a_real_backend")
