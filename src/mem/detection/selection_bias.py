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
    per_class: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_kind": self.experiment_kind,
            "total_ground_truths": self.total_ground_truths,
            "total_detected": self.total_detected,
            "recall": self.recall,
            "missed_cells": [vars(m) for m in self.missed_cells],
            "per_class": self.per_class,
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

    Matching is **within the same image** (``record_id_field``) and **same
    class**, and **one-to-one**: candidate pairs with IoU >= ``iou_threshold``
    are assigned greedily by descending IoU, and each prediction can recover
    at most one ground truth. (An earlier version pooled predictions across
    images and let one prediction match many ground truths, which inflates
    recall in crowded fields.)

    If any ground truth carries a record id, every prediction must carry one
    too; otherwise a ``ValueError`` is raised rather than guessing.
    """
    def key(d):
        v = d.get(record_id_field)
        return None if v is None else str(v)

    if any(key(g) is not None for g in ground_truths) and any(key(p) is None for p in predictions):
        raise ValueError(f"predictions must carry '{record_id_field}' when ground truths do (same-image matching)")

    preds_by: Dict[Any, List[Box]] = {}
    for p in predictions:
        preds_by.setdefault((key(p), p["class_id"]), []).append(Box.from_list(p["bbox_xyxy"]))
    gts_by: Dict[Any, List[int]] = {}
    for i, g in enumerate(ground_truths):
        gts_by.setdefault((key(g), g["class_id"]), []).append(i)

    matched_gt = set()
    for grp, gt_idx in gts_by.items():
        pboxes = preds_by.get(grp, [])
        pairs = []
        for gi in gt_idx:
            gbox = Box.from_list(ground_truths[gi]["bbox_xyxy"])
            for pj, pb in enumerate(pboxes):
                iou = compute_iou(gbox, pb)
                if iou >= iou_threshold:
                    pairs.append((iou, gi, pj))
        used_p = set()
        for iou, gi, pj in sorted(pairs, key=lambda t: -t[0]):
            if gi in matched_gt or pj in used_p:
                continue
            matched_gt.add(gi)
            used_p.add(pj)

    missed: List[MissedCellRecord] = []
    per_class: Dict[str, Dict[str, Any]] = {}
    for i, gt in enumerate(ground_truths):
        name = gt.get("class_name", str(gt["class_id"]))
        c = per_class.setdefault(name, {"ground_truths": 0, "detected": 0})
        c["ground_truths"] += 1
        if i in matched_gt:
            c["detected"] += 1
        else:
            missed.append(MissedCellRecord(
                record_id=str(gt.get(record_id_field, "")),
                class_id=gt["class_id"],
                class_name=name,
                bbox_xyxy=list(gt["bbox_xyxy"]),
            ))
    for c in per_class.values():
        c["recall"] = c["detected"] / c["ground_truths"]

    total_gt = len(ground_truths)
    recall = (len(matched_gt) / total_gt) if total_gt > 0 else 1.0

    return SelectionBiasReport(
        experiment_kind=experiment_kind,
        total_ground_truths=total_gt,
        total_detected=len(matched_gt),
        recall=recall,
        missed_cells=missed,
        per_class=per_class,
    )
