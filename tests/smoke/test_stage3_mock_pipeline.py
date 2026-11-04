"""Smoke tests for Stage 3 mock pipeline (no GPU/Ultralytics required)."""
from __future__ import annotations

import pytest
from PIL import Image

from mem.detection.backend import DetectorConfig, MockDetector, Detection
from mem.detection.metrics import compute_detection_metrics
from mem.detection.patch_extraction import PatchConfig, PatchExtractor


class TestStage3MockPipeline:
    """Test full mock pipeline without GPU/Ultralytics."""

    def test_mock_detection_to_patch_flow(self):
        """Test full flow: mock detection -> metrics -> patch extraction."""
        # Create synthetic image
        img = Image.new("RGB", (512, 512), color=(128, 128, 128))

        # Create mock detections
        mock_dets = [
            Detection(bbox_xyxy=[100, 100, 200, 200], class_id=0, class_name="WBC", confidence=0.9),
            Detection(bbox_xyxy=[300, 300, 380, 380], class_id=1, class_name="RBC", confidence=0.8),
        ]

        # Run mock detector
        config = DetectorConfig()
        detector = MockDetector(config, mock_detections=mock_dets)
        predictions = detector.predict(image_path="dummy.jpg")

        assert len(predictions) == 2

        # Compute metrics
        ground_truths = [
            {"bbox_xyxy": [100, 100, 200, 200], "class_id": 0},
            {"bbox_xyxy": [300, 300, 380, 380], "class_id": 1},
        ]
        class_map = {0: "WBC", 1: "RBC", 2: "Platelet"}

        # Convert predictions to dict format expected by metrics
        pred_dicts = [
            {"bbox_xyxy": p.bbox_xyxy, "class_id": p.class_id, "confidence": p.confidence}
            for p in predictions
        ]

        metrics = compute_detection_metrics(pred_dicts, ground_truths, class_map)

        assert metrics["precision"] == pytest.approx(1.0)
        assert metrics["recall"] == pytest.approx(1.0)

        # Extract patches
        patch_config = PatchConfig(target_size=256)
        extractor = PatchExtractor(patch_config)

        source_record = {
            "record_id": "test_001",
            "dataset_name": "txl_pbc",
            "split": "train",
            "parent_image_id": "img_001",
        }

        for det in predictions:
            record = extractor.extract_from_box(
                img, det.bbox_xyxy, source_record, patch_source="detector_prediction"
            )
            assert record.split == "train"
            assert record.patch_source == "detector_prediction"

    def test_mock_detector_train_validate(self):
        """Test mock detector train/validate."""
        config = DetectorConfig()
        detector = MockDetector(config)

        train_result = detector.train(data_yaml="dummy.yaml", epochs=10)
        assert train_result["status"] == "mock_completed"

        val_result = detector.validate(data_yaml="dummy.yaml")
        assert val_result["status"] == "mock_completed"

    def test_empty_detections(self):
        """Test pipeline with no detections."""
        img = Image.new("RGB", (512, 512))
        config = DetectorConfig()
        detector = MockDetector(config, mock_detections=[])
        predictions = detector.predict(image_path="dummy.jpg")

        assert len(predictions) == 0

        # Metrics with no predictions
        ground_truths = [{"bbox_xyxy": [100, 100, 200, 200], "class_id": 0}]
        class_map = {0: "WBC"}

        metrics = compute_detection_metrics([], ground_truths, class_map)
        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 0.0
