"""Detector selection-bias accounting.

Downstream rare-cell sensitivity cannot exceed a pipeline's own detection
recall: a cell the detector never finds can never reach a later anomaly
stage. This module records detection recall and missed-ground-truth
("missed-cell") examples explicitly, and distinguishes two experiment kinds
the contract requires be kept separate:

- "ground_truth" / "direct_crop": patches came from annotated boxes or
  whole-image direct crops, never passed through the detector.
- "detector_crop": patches came from the detector's own predictions, so
  whatever the detector misses is invisible to every stage downstream.

Nothing here runs a detector or trains anything; it consumes already-computed
predictions/ground-truths (e.g. from `mem.detection.metrics`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Sequence

from mem.detection.metrics import Box, compute_iou

ExperimentKind = Literal["ground_truth", "direct_crop", "detector_crop"]


@dataclass
class MissedCellRecord:
    """One ground-truth box the detector failed to recover."""
    record_id: str
    class_id: int
    class_name: str
    bbox_xyxy: List[float]


@dataclass
class SelectionBiasReport:
    experiment_kind: ExperimentKind
    total_ground_truths: int
    total_detected: int
    recall: float
    missed_cells: List[MissedCellRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_kind": self.experiment_kind,
            "total_ground_truths": self.total_ground_truths,
            "total_detected": self.total_detected,
            "recall": self.recall,
            "missed_cells": [vars(m) for m in self.missed_cells],
        }


def compute_selection_bias_report(
    predictions: Sequence[Dict[str, Any]],
    ground_truths: Sequence[Dict[str, Any]],
    *,
    experiment_kind: ExperimentKind,
    iou_threshold: float = 0.5,
    record_id_field: str = "record_id",
) -> SelectionBiasReport:
    """Compute recall and the explicit list of missed ground-truth cells.

    `ground_truths` entries need `bbox_xyxy`, `class_id`, `class_name`, and
    (if available) `record_id_field`. A ground truth with no matching
    prediction of the same class at `iou_threshold` is recorded as missed.
    """
    if experiment_kind == "detector_crop" and not predictions and ground_truths:
        # Not an error -- a detector_crop experiment that misses every cell
        # is exactly the degenerate case this module exists to surface, not
        # to hide behind a silently-empty report.
        pass

    pred_boxes_by_class: Dict[int, List[Box]] = {}
    for p in predictions:
        pred_boxes_by_class.setdefault(p["class_id"], []).append(Box.from_list(p["bbox_xyxy"]))

    missed: List[MissedCellRecord] = []
    matched = 0
    for gt in ground_truths:
        gt_box = Box.from_list(gt["bbox_xyxy"])
        class_preds = pred_boxes_by_class.get(gt["class_id"], [])
        best_iou = max((compute_iou(gt_box, pb) for pb in class_preds), default=0.0)
        if best_iou >= iou_threshold:
            matched += 1
        else:
            missed.append(MissedCellRecord(
                record_id=str(gt.get(record_id_field, "")),
                class_id=gt["class_id"],
                class_name=gt.get("class_name", str(gt["class_id"])),
                bbox_xyxy=list(gt["bbox_xyxy"]),
            ))

    total_gt = len(ground_truths)
    recall = (matched / total_gt) if total_gt > 0 else 1.0

    return SelectionBiasReport(
        experiment_kind=experiment_kind,
        total_ground_truths=total_gt,
        total_detected=matched,
        recall=recall,
        missed_cells=missed,
    )
