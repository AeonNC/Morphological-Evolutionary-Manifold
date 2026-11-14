"""Detection metrics: IoU, precision, recall, F1, AP, mAP.

All metrics are computed from actual predictions and ground truths.
No fabricated or hardcoded values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Box:
    """Bounding box in xyxy format."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_list(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_list(cls, coords: List[float]) -> "Box":
        if len(coords) != 4:
            raise ValueError(f"Box requires 4 coordinates, got {len(coords)}")
        return cls(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3])


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Compute Intersection over Union (IoU) between two boxes."""
    x1 = max(box_a.x1, box_b.x1)
    y1 = max(box_a.y1, box_b.y1)
    x2 = min(box_a.x2, box_b.x2)
    y2 = min(box_a.y2, box_b.y2)

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = box_a.area + box_b.area - intersection

    if union <= 0:
        return 0.0
    return intersection / union


AP_METHODOLOGY = "voc_11_point_interpolation"
"""Identifies the AP estimator this module uses.

This is a classic VOC-style 11-point interpolated AP, NOT the continuous,
101-point COCO-style AP that `map50`/`map50_95` would imply by name alone.
The two are not numerically equivalent and must not be reported
interchangeably. For primary benchmark reporting, use
`mem.detection.backend.UltralyticsYOLODetector.validate()`, which returns
Ultralytics' own COCO-style `box.map50`/`box.map` computed by its standard
evaluator -- this module's output is a secondary/custom cross-check, kept
for environments/tests where a full detector run isn't being exercised.
"""


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using 11-point interpolation.

    See `AP_METHODOLOGY`: this is VOC-style 11-point AP, not COCO AP.
    """
    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11.0
    return float(ap)


def _match_predictions_to_ground_truths(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    class_id: int,
    iou_threshold: float,
) -> tuple:
    """Match predictions to ground truths for a single class.

    Returns:
        Tuple of (tp, fp, fn, recalls_array, precisions_array).
    """
    class_preds = [
        (Box.from_list(p["bbox_xyxy"]), p.get("confidence", 1.0))
        for p in predictions if p["class_id"] == class_id
    ]
    class_gts = [
        Box.from_list(gt["bbox_xyxy"])
        for gt in ground_truths if gt["class_id"] == class_id
    ]

    num_gt = len(class_gts)
    num_preds = len(class_preds)

    if num_gt == 0:
        # No ground truth: all predictions are FP
        return 0, num_preds, 0, np.array([]), np.array([])

    if num_preds == 0:
        # No predictions: all ground truths are FN
        return 0, 0, num_gt, np.array([]), np.array([])

    # Sort predictions by confidence (descending)
    class_preds.sort(key=lambda x: x[1], reverse=True)

    # Match predictions to ground truths
    gt_matched = [False] * num_gt
    tp = np.zeros(num_preds)
    fp = np.zeros(num_preds)

    for pred_idx, (pred_box, _) in enumerate(class_preds):
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(class_gts):
            if gt_matched[gt_idx]:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp[pred_idx] = 1.0
            gt_matched[best_gt_idx] = True
        else:
            fp[pred_idx] = 1.0

    # Compute cumulative TP and FP
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)

    # Compute precision and recall at each threshold
    recalls = tp_cumsum / num_gt
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)

    total_tp = int(tp.sum())
    total_fp = int(fp.sum())
    total_fn = num_gt - total_tp

    return total_tp, total_fp, total_fn, recalls, precisions


def compute_detection_metrics(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    class_map: Optional[Dict[int, str]] = None,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute detection metrics from predictions and ground truths.

    Args:
        predictions: List of prediction dicts with 'bbox_xyxy', 'class_id', 'confidence'.
        ground_truths: List of ground-truth dicts with 'bbox_xyxy', 'class_id'.
        class_map: Optional mapping from class_id to class_name.
        iou_threshold: IoU threshold for matching.

    Returns:
        Dictionary with precision, recall, F1, AP@0.50, mAP@0.50:0.95, per-class metrics.
    """
    if class_map is None:
        class_map = {0: "WBC", 1: "RBC", 2: "Platelet"}

    class_ids = sorted(class_map.keys())

    per_class_results: Dict[str, Dict[str, Any]] = {}
    all_aps = []

    for class_id in class_ids:
        class_name = class_map[class_id]
        total_tp, total_fp, total_fn, recalls, precisions = _match_predictions_to_ground_truths(
            predictions, ground_truths, class_id, iou_threshold
        )

        num_gt = sum(1 for gt in ground_truths if gt["class_id"] == class_id)
        num_preds = sum(1 for p in predictions if p["class_id"] == class_id)

        if num_gt == 0 and num_preds == 0:
            per_class_results[class_name] = {
                "precision": None,
                "recall": None,
                "f1": None,
                "ap": None,
                "num_predictions": 0,
                "num_ground_truths": 0,
                "false_positives": 0,
                "false_negatives": 0,
            }
            continue

        # Compute AP
        if len(recalls) > 0 and num_gt > 0:
            ap = compute_ap(recalls, precisions)
        else:
            ap = 0.0

        all_aps.append(ap)

        # Compute final metrics
        precision = total_tp / (total_tp + total_fp + 1e-10)
        recall = total_tp / (total_tp + total_fn + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)

        per_class_results[class_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "ap": float(ap),
            "num_predictions": num_preds,
            "num_ground_truths": num_gt,
            "false_positives": total_fp,
            "false_negatives": total_fn,
        }

    # Compute mAP@0.50
    map50 = float(np.mean(all_aps)) if all_aps else 0.0

    # Compute mAP@0.50:0.95
    iou_thresholds = np.arange(0.50, 0.96, 0.05)
    map_values = []

    for iou_thresh in iou_thresholds:
        aps_at_thresh = []
        for class_id in class_ids:
            _, _, _, recalls, precisions = _match_predictions_to_ground_truths(
                predictions, ground_truths, class_id, iou_thresh
            )
            num_gt = sum(1 for gt in ground_truths if gt["class_id"] == class_id)
            if num_gt > 0 and len(recalls) > 0:
                ap = compute_ap(recalls, precisions)
                aps_at_thresh.append(ap)
        if aps_at_thresh:
            map_values.append(float(np.mean(aps_at_thresh)))

    map_50_95 = float(np.mean(map_values)) if map_values else 0.0

    # Overall metrics
    total_preds = len(predictions)
    total_gts = len(ground_truths)
    total_tp = sum(r.get("num_predictions", 0) - r.get("false_positives", 0) for r in per_class_results.values() if r.get("precision") is not None)
    total_fp = sum(r.get("false_positives", 0) for r in per_class_results.values())
    total_fn = sum(r.get("false_negatives", 0) for r in per_class_results.values())

    overall_precision = total_tp / (total_tp + total_fp + 1e-10)
    overall_recall = total_tp / (total_tp + total_fn + 1e-10)
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall + 1e-10)

    return {
        "precision": float(overall_precision),
        "recall": float(overall_recall),
        "f1": float(overall_f1),
        "map50": map50,
        "map50_95": map_50_95,
        "ap_methodology": AP_METHODOLOGY,
        "is_coco_style_ap": False,
        "per_class": per_class_results,
        "total_predictions": total_preds,
        "total_ground_truths": total_gts,
        "total_true_positives": int(total_tp),
        "total_false_positives": int(total_fp),
        "total_false_negatives": int(total_fn),
        "iou_threshold": iou_threshold,
        "class_map": {str(k): v for k, v in class_map.items()},
    }


def compute_confusion_matrix(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    class_map: Dict[int, str],
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Compute confusion matrix for detection.

    Rows = ground truth, Columns = predictions. Last row/column = background.
    """
    num_classes = len(class_map)
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    for class_id in sorted(class_map.keys()):
        class_preds = [
            Box.from_list(p["bbox_xyxy"])
            for p in predictions if p["class_id"] == class_id
        ]
        class_gts = [
            Box.from_list(gt["bbox_xyxy"])
            for gt in ground_truths if gt["class_id"] == class_id
        ]

        gt_matched = [False] * len(class_gts)

        for pred_box in class_preds:
            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, gt_box in enumerate(class_gts):
                if gt_matched[gt_idx]:
                    continue
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                cm[class_id, class_id] += 1
                gt_matched[best_gt_idx] = True
            else:
                cm[num_classes, class_id] += 1

        for gt_idx, matched in enumerate(gt_matched):
            if not matched:
                cm[class_id, num_classes] += 1

    return cm
