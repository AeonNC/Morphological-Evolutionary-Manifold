"""Smear review assistant: detect WBCs, classify each one, and pre-sort them for a human reviewer.

Intended use (Research Use Only): a reviewer uploads a peripheral-blood-smear field image;
the assistant proposes a WBC differential and routes every uncertain cell to a review queue.
The reviewer, not the software, decides every label. Nothing here is a diagnosis.

Design:
- This module's core (``ReviewPolicy``, ``review_reasons``, ``differential``, ``build_report``)
  is pure NumPy/stdlib, so the safety-relevant routing logic is unit-tested without a GPU.
- ``SmearReviewPipeline`` wires the real models: the Layer 03 YOLO11s detector (TXL-PBC) and a
  Layer 05/06 cell classifier (MLL23) with its Layer 07 val-fitted temperature. Heavy imports
  are lazy.
- Known limitation, surfaced in every report: the detector and the classifier were trained on
  different datasets (TXL-PBC fields vs MLL23 single-cell images). Crops from a new scanner,
  stain or magnification are out of distribution until a joint evaluation exists.

Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, molecular
profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DISCLAIMER = (
    "Research Use Only. Not validated for clinical diagnosis. Every cell label is a "
    "suggestion for a qualified reviewer, who makes all final calls."
)
KNOWN_LIMITATIONS = (
    "Detector (TXL-PBC) and classifier (MLL23) were trained on different datasets; no joint "
    "detector-to-classifier evaluation exists yet.",
    "Classifier evaluated with image-level splits (no patient ids); performance on new "
    "scanners, stains or magnifications is unknown.",
    "Classes with few training cells (e.g. reactive/neoplastic lymphocytes) are least reliable.",
)


class ReviewAssistantError(RuntimeError):
    """Raised instead of returning a partial or unverifiable result."""


@dataclass(frozen=True)
class ReviewPolicy:
    """When a cell must go to the human review queue.

    Thresholds must be chosen on validation data (never test) and recorded with the report.
    """
    min_top1_prob: float = 0.90
    min_margin: float = 0.20
    min_det_conf: float = 0.50
    always_review_labels: frozenset = field(default_factory=frozenset)
    min_neighbour_agreement: float = 0.0
    min_reference_similarity: float = 0.0
    source: str = "UNSET: choose thresholds on val and record the evidence here"

    def __post_init__(self) -> None:
        for name in ("min_top1_prob", "min_margin", "min_det_conf", "min_neighbour_agreement",
                     "min_reference_similarity"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")


def review_reasons(probs: np.ndarray, names: Sequence[str], det_conf: float,
                   policy: ReviewPolicy) -> Tuple[str, ...]:
    """Return why one cell needs human review (empty tuple = confident call).

    ``probs`` are the calibrated class probabilities of a single cell (sum to 1).
    """
    p = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-p)
    top, second = order[0], order[1] if len(order) > 1 else order[0]
    reasons = []
    if p[top] < policy.min_top1_prob:
        reasons.append(f"low_confidence: top class {names[top]} at {p[top]:.2f} < {policy.min_top1_prob:.2f}")
    if len(order) > 1 and p[top] - p[second] < policy.min_margin:
        reasons.append(f"close_alternative: {names[second]} at {p[second]:.2f} vs {names[top]} at {p[top]:.2f}")
    if det_conf < policy.min_det_conf:
        reasons.append(f"weak_detection: detector confidence {det_conf:.2f} < {policy.min_det_conf:.2f}")
    if names[top] in policy.always_review_labels:
        reasons.append(f"always_review_class: {names[top]} is always shown to the reviewer")
    return tuple(reasons)


class ReferenceIndex:
    """Nearest labelled reference cells in the classifier's embedding space (cosine similarity).

    Built only from training-partition embeddings, so the explanation never shows a val/test cell.
    The neighbours are an example-based explanation ("looks most like these confirmed cells");
    they are model features, not a statement about biology.
    """

    def __init__(self, embeddings: np.ndarray, labels: Sequence[int], ids: Sequence[str],
                 names: Sequence[str]) -> None:
        e = np.asarray(embeddings, dtype=np.float32)
        if e.ndim != 2 or len(e) != len(labels) or len(e) != len(ids):
            raise ReviewAssistantError("reference embeddings, labels and ids must align")
        self.e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)
        self.labels, self.ids, self.names = np.asarray(labels, dtype=int), list(ids), list(names)

    def query(self, emb: np.ndarray, k: int = 5) -> List[Tuple[str, str, float]]:
        q = np.asarray(emb, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        sim = self.e @ q
        top = np.argsort(-sim)[:k]
        return [(self.ids[j], self.names[self.labels[j]], float(sim[j])) for j in top]


def neighbour_agreement(neighbours: Sequence[Tuple[str, str, float]], label: str) -> float:
    return sum(n[1] == label for n in neighbours) / len(neighbours) if neighbours else 0.0


@dataclass(frozen=True)
class CellCall:
    cell_index: int
    bbox_xyxy: Tuple[float, float, float, float]
    det_conf: float
    label: str
    prob: float
    top3: Tuple[Tuple[str, float], ...]
    review: Tuple[str, ...]
    neighbours: Tuple[Tuple[str, str, float], ...] = ()

    @property
    def needs_review(self) -> bool:
        return bool(self.review)


def make_call(i: int, bbox: Sequence[float], det_conf: float, probs: np.ndarray,
              names: Sequence[str], policy: ReviewPolicy,
              neighbours: Sequence[Tuple[str, str, float]] = ()) -> CellCall:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 1 or len(probs) != len(names):
        raise ReviewAssistantError(f"probs shape {probs.shape} does not match {len(names)} classes")
    if not np.isfinite(probs).all() or abs(probs.sum() - 1.0) > 1e-4:
        raise ReviewAssistantError("probabilities are not a finite distribution")
    order = np.argsort(-probs)
    top3 = tuple((names[j], float(probs[j])) for j in order[:3])
    reasons = review_reasons(probs, names, det_conf, policy)
    label = names[order[0]]
    if neighbours and policy.min_neighbour_agreement > 0:
        agree = neighbour_agreement(neighbours, label)
        if agree < policy.min_neighbour_agreement:
            maj = max({n[1] for n in neighbours}, key=lambda l: sum(n[1] == l for n in neighbours))
            reasons += (f"neighbours_disagree: only {agree:.0%} of the {len(neighbours)} most similar reference "
                        f"cells are {label}; most are {maj}",)
    if neighbours and policy.min_reference_similarity > 0:
        best = max(n[2] for n in neighbours)
        if best < policy.min_reference_similarity:
            reasons += (f"unfamiliar_appearance: closest reference cell similarity {best:.2f} < "
                        f"{policy.min_reference_similarity:.2f} (unlike the training cells)",)
    return CellCall(i, tuple(float(v) for v in bbox), float(det_conf), label,
                    float(probs[order[0]]), top3, reasons, tuple(neighbours))


def differential(calls: Sequence[CellCall]) -> Dict[str, Any]:
    """Provisional differential. Confident and review-queue cells are counted separately so the
    reviewer sees how much of each class still depends on their decision."""
    rows: Dict[str, Dict[str, int]] = {}
    for c in calls:
        r = rows.setdefault(c.label, {"confident": 0, "needs_review": 0})
        r["needs_review" if c.needs_review else "confident"] += 1
    n = len(calls)
    table = [{"label": k, **v, "total": v["confident"] + v["needs_review"],
              "percent_of_detected": round(100.0 * (v["confident"] + v["needs_review"]) / n, 1) if n else 0.0}
             for k, v in sorted(rows.items(), key=lambda kv: -(kv[1]["confident"] + kv[1]["needs_review"]))]
    n_review = sum(c.needs_review for c in calls)
    return {"n_cells": n, "n_needs_review": n_review, "n_confident": n - n_review, "by_label": table}


def build_report(calls: Sequence[CellCall], *, image_sha256: str, provenance: Dict[str, Any],
                 policy: ReviewPolicy) -> Dict[str, Any]:
    return {
        "disclaimer": DISCLAIMER,
        "known_limitations": list(KNOWN_LIMITATIONS),
        "image_sha256": image_sha256,
        "provenance": provenance,
        "review_policy": {**asdict(policy), "always_review_labels": sorted(policy.always_review_labels)},
        "differential_provisional": differential(calls),
        "cells": [{**asdict(c), "needs_review": c.needs_review} for c in calls],
        "review_queue_order": [c.cell_index for c in sorted((c for c in calls if c.needs_review),
                                                              key=lambda c: c.prob)],
    }


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def square_crop_box(bbox: Sequence[float], img_w: int, img_h: int, margin: float = 0.15) -> Tuple[int, int, int, int]:
    """Square box around a detection, expanded by ``margin`` and clipped to the image."""
    x1, y1, x2, y2 = bbox
    if not (x2 > x1 and y2 > y1):
        raise ReviewAssistantError(f"degenerate box {bbox}")
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + margin) / 2
    l, t = max(0, int(round(cx - half))), max(0, int(round(cy - half)))
    r, b = min(img_w, int(round(cx + half))), min(img_h, int(round(cy + half)))
    if r - l < 4 or b - t < 4:
        raise ReviewAssistantError(f"crop too small after clipping: {bbox}")
    return l, t, r, b


def softmax_t(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ReviewAssistantError("temperature must be positive")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class SmearReviewPipeline:
    """Real models end to end. All provenance (checkpoint hashes, temperature, commit) goes into
    every report; loading fails closed if a hash or file is missing."""

    def __init__(self, detector_weights: Path, classifier_run_dir: Path, calibration_json: Path,
                 policy: ReviewPolicy, device: Optional[str] = None, det_conf: float = 0.25,
                 crop_margin: float = 0.15, reference_outputs: Optional[Path] = None,
                 n_neighbours: int = 5) -> None:
        import torch

        from mem.models.wrapper import MEMRepresentationModel
        from mem.training.checkpointing import CheckpointManager

        self.policy, self.det_conf, self.crop_margin = policy, det_conf, crop_margin
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        detector_weights, run_dir = Path(detector_weights), Path(classifier_run_dir)
        for p in (detector_weights, run_dir / "run_manifest.json", run_dir / "label_mapping.json",
                  run_dir / "checkpoints" / "best_checkpoint.pt", calibration_json):
            if not Path(p).exists():
                raise ReviewAssistantError(f"missing required file: {p}")

        from ultralytics import YOLO
        self.detector = YOLO(str(detector_weights))
        names = {int(k): str(v) for k, v in (self.detector.names or {}).items()}
        wbc = [k for k, v in names.items() if v.lower() == "wbc"]
        if len(wbc) != 1:
            raise ReviewAssistantError(f"detector has no unique 'WBC' class: {names}")
        self.wbc_class = wbc[0]

        man = json.loads((run_dir / "run_manifest.json").read_text())
        if man.get("status") != "COMPLETED_VAL":
            raise ReviewAssistantError(f"classifier run status {man.get('status')!r}")
        cfg = man["config"]
        mapping = json.loads((run_dir / "label_mapping.json").read_text())["mapping"]
        self.names = sorted(mapping, key=mapping.get)
        tasks = {"cell_type": {"enabled": True, "type": "multiclass", "num_classes": len(self.names),
                               "loss_weight": 1.0}}
        self.model = MEMRepresentationModel(backbone_name=cfg["backbone"], embedding_dim=cfg["embedding_dim"],
                                            projection_dim=cfg["projection_dim"], task_configs=tasks,
                                            use_gla=cfg["use_gla"], pretrained=False)
        if hasattr(self.model, "materialize"):
            self.model.materialize()
        best = run_dir / "checkpoints" / "best_checkpoint.pt"
        CheckpointManager(run_dir / "checkpoints", run_id=cfg["run_id"]).load(best, self.model, verify=True)
        self.model.to(self.device).eval()
        self.size = int(cfg["image_size"])
        cal = json.loads(Path(calibration_json).read_text())
        self.temperature = float(cal["temperature"])
        self.provenance = {
            "detector_weights_sha256": hashlib.sha256(detector_weights.read_bytes()).hexdigest(),
            "classifier_run_id": cfg["run_id"],
            "classifier_checkpoint_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
            "classifier_commit": man.get("git", {}).get("commit"),
            "temperature_from_val": self.temperature,
            "classes": list(self.names),
            "crop_margin": crop_margin,
        }
        self.reference, self.n_neighbours = None, n_neighbours
        if reference_outputs is not None:
            ref_npz = Path(reference_outputs)
            ref_meta = json.loads(ref_npz.with_suffix(".json").read_text())
            if ref_meta.get("split") != "train":
                raise ReviewAssistantError("reference cells must come from the training partition only")
            if ref_meta.get("checkpoint_sha256") != self.provenance["classifier_checkpoint_sha256"]:
                raise ReviewAssistantError("reference embeddings were made by a different checkpoint")
            z = np.load(ref_npz, allow_pickle=False)
            self.reference = ReferenceIndex(z["embeddings"], z["labels"], [str(i) for i in z["ids"]], self.names)
            self.provenance["reference_outputs_sha256"] = hashlib.sha256(ref_npz.read_bytes()).hexdigest()
            self.provenance["reference_n_cells"] = len(self.reference.ids)

    def classify(self, images, return_embeddings: bool = False):
        """Calibrated class probabilities for a list of PIL images, preprocessed exactly like the
        training cache (PIL bilinear resize to a square, ImageNet normalisation)."""
        import torch
        from PIL import Image

        arr = np.stack([np.asarray(im.convert("RGB").resize((self.size, self.size), Image.BILINEAR)) for im in images])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255.0)
        m = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        s = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.no_grad():
            out = self.model(((x - m) / s).to(self.device))
        probs = softmax_t(out.logits["cell_type"].float().cpu().numpy(), self.temperature)
        if return_embeddings:
            return probs, out.embeddings.float().cpu().numpy()
        return probs

    def detect(self, img):
        res = self.detector.predict(img, conf=self.det_conf, verbose=False)[0]
        return [(b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes if int(b.cls[0]) == self.wbc_class]

    def analyse(self, image_bytes: bytes) -> Tuple[Dict[str, Any], List[CellCall]]:
        import io

        from PIL import Image

        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:  # noqa: BLE001 - surfaced to the user, never swallowed
            raise ReviewAssistantError(f"cannot decode image: {e}") from e
        dets = self.detect(img)
        calls: List[CellCall] = []
        self.last_embeddings = np.zeros((0, 0), dtype=np.float32)
        if dets:
            crops = [img.crop(square_crop_box(bbox, img.width, img.height, self.crop_margin)) for bbox, _ in dets]
            probs, embs = self.classify(crops, return_embeddings=True)
            self.last_embeddings = embs  # for case-level diversity/topology and the embedding map
            calls = [make_call(i, bbox, dc, probs[i], self.names, self.policy,
                               self.reference.query(embs[i], self.n_neighbours) if self.reference else ())
                     for i, (bbox, dc) in enumerate(dets)]
        report = build_report(calls, image_sha256=sha256_bytes(image_bytes), provenance=self.provenance,
                              policy=self.policy)
        return report, calls
