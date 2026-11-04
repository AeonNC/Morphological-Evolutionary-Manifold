"""Red-team tests for detection security."""
from __future__ import annotations

import pytest
from PIL import Image

from mem.detection.backend import DetectorConfig, MockDetector, create_detector
from mem.detection.metrics import compute_detection_metrics


class TestDetectorRedteam:
    """Red-team tests for detector security."""

    def test_ultralytics_missing_error(self):
        """Missing Ultralytics raises actionable error."""
        from mem.detection.backend import UltralyticsYOLODetector

        detector = UltralyticsYOLODetector()
        with pytest.raises(ImportError) as exc_info:
            detector._load_model()
        assert "pip install ultralytics" in str(exc_info.value)

    def test_invalid_config_rejected(self):
        """Invalid detector config is rejected."""
        config = DetectorConfig(confidence_threshold=1.5)
        with pytest.raises(ValueError):
            create_detector(config, backend="mock")

    def test_mock_detector_returns_valid_predictions(self):
        """Mock detector returns valid predictions."""
        config = DetectorConfig()
        detector = MockDetector(config)
        predictions = detector.predict(image_path="dummy.jpg")
        assert isinstance(predictions, list)

    def test_mock_detector_with_custom_detections(self):
        """Mock detector with custom detections."""
        from mem.detection.backend import Detection

        mock_dets = [
            Detection(bbox_xyxy=[10, 10, 50, 50], class_id=0, class_name="WBC", confidence=0.9),
        ]
        config = DetectorConfig()
        detector = MockDetector(config, mock_detections=mock_dets)
        predictions = detector.predict(image_path="dummy.jpg")

        assert len(predictions) == 1
        assert predictions[0].class_name == "WBC"
        assert predictions[0].confidence == 0.9

    def test_unknown_backend_rejected(self):
        """Unknown backend is rejected."""
        with pytest.raises(ValueError):
            create_detector(backend="unknown")

    def test_malformed_predictions_rejected(self):
        """Malformed predictions are handled gracefully."""
        # Predictions with invalid class_id
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 99, "confidence": 0.9},
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC", 1: "RBC", 2: "Platelet"}

        # Should not crash — class 99 is not in class_map so it's ignored
        result = compute_detection_metrics(predictions, ground_truths, class_map)
        assert result["total_ground_truths"] == 1

    def test_confidence_out_of_range(self):
        """Confidence outside [0,1] is handled."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 1.5},
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC"}

        # Should not crash
        result = compute_detection_metrics(predictions, ground_truths, class_map)
        assert result["total_predictions"] == 1

    def test_invalid_box_output(self):
        """Invalid box output is handled."""
        predictions = [
            {"bbox_xyxy": [10, 10, 0, 0], "class_id": 0, "confidence": 0.9},  # Reversed
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC"}

        # Should not crash — invalid box has zero area
        result = compute_detection_metrics(predictions, ground_truths, class_map)
        assert result["total_predictions"] == 1
