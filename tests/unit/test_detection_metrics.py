"""Unit tests for detection metrics with known synthetic cases."""
from __future__ import annotations

import numpy as np
import pytest

from mem.detection.metrics import (
    Box,
    compute_iou,
    compute_ap,
    compute_detection_metrics,
    compute_confusion_matrix,
)


class TestIoU:
    """Test IoU computation."""

    def test_identical_boxes(self):
        """Identical boxes have IoU = 1.0."""
        box = Box(0, 0, 10, 10)
        assert compute_iou(box, box) == 1.0

    def test_non_overlapping_boxes(self):
        """Non-overlapping boxes have IoU = 0.0."""
        box_a = Box(0, 0, 10, 10)
        box_b = Box(20, 20, 30, 30)
        assert compute_iou(box_a, box_b) == 0.0

    def test_partial_overlap(self):
        """Partially overlapping boxes have correct IoU."""
        box_a = Box(0, 0, 10, 10)
        box_b = Box(5, 5, 15, 15)
        # Intersection = 5*5 = 25, Union = 100 + 100 - 25 = 175
        expected_iou = 25 / 175
        assert abs(compute_iou(box_a, box_b) - expected_iou) < 1e-6

    def test_contained_box(self):
        """Contained box has correct IoU."""
        box_a = Box(0, 0, 10, 10)
        box_b = Box(2, 2, 8, 8)
        # Intersection = 6*6 = 36, Union = 100
        expected_iou = 36 / 100
        assert abs(compute_iou(box_a, box_b) - expected_iou) < 1e-6


class TestDetectionMetrics:
    """Test detection metrics on known synthetic cases."""

    def test_perfect_predictions(self):
        """Perfect predictions give precision=1, recall=1, f1=1."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 1, "confidence": 0.8},
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 1},
        ]
        class_map = {0: "WBC", 1: "RBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
        assert result["f1"] == pytest.approx(1.0)
        assert result["map50"] == pytest.approx(1.0)

    def test_false_positive(self):
        """Extra prediction reduces precision."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9},
            {"bbox_xyxy": [50, 50, 60, 60], "class_id": 0, "confidence": 0.7},  # FP
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        assert result["precision"] == pytest.approx(0.5)
        assert result["recall"] == pytest.approx(1.0)
        assert result["total_false_positives"] == 1

    def test_false_negative(self):
        """Missing prediction reduces recall."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9},
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 0},  # Missed
        ]
        class_map = {0: "WBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(0.5)
        assert result["total_false_negatives"] == 1

    def test_empty_predictions(self):
        """Empty predictions give zero precision/recall."""
        predictions = []
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        assert result["precision"] == 0.0
        assert result["recall"] == 0.0

    def test_empty_ground_truth(self):
        """Empty ground truth with predictions gives zero precision."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9},
        ]
        ground_truths = []
        class_map = {0: "WBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        assert result["precision"] == 0.0
        assert result["recall"] == 0.0

    def test_wrong_class(self):
        """Wrong class prediction is a false positive."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 1, "confidence": 0.9},  # Wrong class
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC", 1: "RBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        # The prediction for class 1 is a FP (no GT for class 1)
        # The GT for class 0 is a FN (no correct prediction for class 0)
        assert result["per_class"]["WBC"]["recall"] == 0.0
        assert result["per_class"]["RBC"]["precision"] == 0.0

    def test_per_class_metrics(self):
        """Per-class metrics are computed correctly."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 1, "confidence": 0.8},
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 1},
        ]
        class_map = {0: "WBC", 1: "RBC"}

        result = compute_detection_metrics(predictions, ground_truths, class_map)

        assert "WBC" in result["per_class"]
        assert "RBC" in result["per_class"]
        assert result["per_class"]["WBC"]["precision"] == pytest.approx(1.0)
        assert result["per_class"]["RBC"]["precision"] == pytest.approx(1.0)


class TestConfusionMatrix:
    """Test confusion matrix computation."""

    def test_perfect_predictions(self):
        """Perfect predictions give diagonal confusion matrix."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 1},
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
            {"bbox_xyxy": [20, 20, 30, 30], "class_id": 1},
        ]
        class_map = {0: "WBC", 1: "RBC"}

        cm = compute_confusion_matrix(predictions, ground_truths, class_map)

        # 2 classes + background = 3x3
        assert cm.shape == (3, 3)
        assert cm[0, 0] == 1  # WBC correct
        assert cm[1, 1] == 1  # RBC correct
        assert cm[2, 2] == 0  # No background matches

    def test_false_positive_in_matrix(self):
        """False positives appear in background row."""
        predictions = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
            {"bbox_xyxy": [50, 50, 60, 60], "class_id": 0},  # FP
        ]
        ground_truths = [
            {"bbox_xyxy": [0, 0, 10, 10], "class_id": 0},
        ]
        class_map = {0: "WBC"}

        cm = compute_confusion_matrix(predictions, ground_truths, class_map)

        assert cm[0, 0] == 1  # Correct detection
        assert cm[1, 0] == 1  # FP in background row, class 0 col
