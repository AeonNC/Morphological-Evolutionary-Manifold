"""Layer 04: lineage-tracked WBC patch extraction from TXL-PBC.

Two experiment kinds, kept separate (Shared Project Contract, DETECTOR
SELECTION BIAS):

* ``ground_truth`` - crops from annotated WBC boxes;
* ``detector_prediction`` - crops from the selected detector's WBC boxes,
  each linked to the ground-truth WBC it overlaps (IoU >= 0.5, one-to-one)
  or marked unmatched (a candidate false positive).

Every patch inherits its partition from the membership lock (never from a
caller-provided string), records the source image hash (re-verified against
the lock), the original-image box, padding/clipping details, the detector
checkpoint hash and confidence, and the patch's own pixel hash. WBC is a
cell *type*; patches carry no disease label.

Test-partition patches are produced only with ``include_test=True`` and the
access is appended to ``test_access_log.jsonl``.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from mem.detection.membership_lock import MembershipLock, MembershipLockError
from mem.detection.metrics import Box, compute_iou
from mem.detection.patch_extraction import PatchConfig, PatchExtractionError, PatchExtractor
from mem.detection.recall_analysis import yolo_label_to_xyxy
from mem.detection.yolo_dataset import _label_member

WBC_CLASS_ID = 0


def _one_to_one(dets: Sequence[List[float]], gts: Sequence[List[float]], thr: float = 0.5) -> Dict[int, int]:
    pairs = sorted(((compute_iou(Box.from_list(d), Box.from_list(g)), i, j)
                    for i, d in enumerate(dets) for j, g in enumerate(gts)), reverse=True)
    used_d, used_g, out = set(), set(), {}
    for iou, i, j in pairs:
        if iou < thr:
            break
        if i in used_d or j in used_g:
            continue
        used_d.add(i)
        used_g.add(j)
        out[i] = j
    return out


def extract_wbc_patches(
    lock: MembershipLock,
    archive: Path,
    out_dir: Path,
    *,
    mode: str,
    splits: Sequence[str] = ("train", "val"),
    include_test: bool = False,
    test_reason: str = "",
    requested_by: str = "",
    checkpoint: Optional[Path] = None,
    detector_run_id: Optional[str] = None,
    conf: float = 0.25,
    imgsz: int = 640,
    config: Optional[PatchConfig] = None,
    yolo_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Extract WBC patches; returns a summary and writes ``patches.jsonl``."""
    from PIL import Image

    if mode not in ("ground_truth", "detector_prediction"):
        raise ValueError(f"unknown mode {mode!r}")
    lock.verify(require_approval=True)
    splits = list(splits)
    if "test" in splits and not include_test:
        raise MembershipLockError("test partition requested without include_test=True")
    if include_test:
        if not test_reason.strip() or not requested_by.strip():
            raise ValueError("test access needs test_reason and requested_by")
        if "test" not in splits:
            splits.append("test")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to write into non-empty {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if include_test:
        with open(out_dir / "test_access_log.jsonl", "a") as f:
            f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "requested_by": requested_by,
                                "reason": test_reason, "mode": mode}) + "\n")

    det_info: Dict[str, Any] = {}
    model = None
    if mode == "detector_prediction":
        if checkpoint is None:
            raise ValueError("detector_prediction mode needs a checkpoint")
        h = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        det_info = {"run_id": detector_run_id, "model_name": Path(checkpoint).name, "checkpoint_hash": h}
        if yolo_factory is None:
            from ultralytics import YOLO as yolo_factory  # noqa: N813
        model = yolo_factory(str(checkpoint))

    extractor = PatchExtractor(config or PatchConfig())
    counts: Dict[str, Dict[str, int]] = {}
    errors: List[Dict[str, str]] = []
    with zipfile.ZipFile(archive) as z, open(out_dir / "patches.jsonl", "w") as out:
        for split in splits:
            c = counts.setdefault(split, {"images": 0, "gt_wbc": 0, "patches": 0, "matched_gt": 0, "unmatched": 0})
            for rid in lock.ids(split):
                m = lock.members[rid]
                data = z.read(m["member"])
                sha = hashlib.sha256(data).hexdigest()
                if sha != m["file_sha256"]:
                    raise MembershipLockError(f"Hash mismatch for {rid}")
                im = Image.open(io.BytesIO(data)).convert("RGB")
                c["images"] += 1
                gt_boxes, seen = [], set()
                for line in z.read(_label_member(m["member"])).decode().splitlines():
                    if line.strip() and line.strip() not in seen:
                        seen.add(line.strip())
                        g = yolo_label_to_xyxy(line, *im.size)
                        if g["class_id"] == WBC_CLASS_ID:
                            gt_boxes.append(g["bbox_xyxy"])
                c["gt_wbc"] += len(gt_boxes)
                src = {"record_id": rid, "dataset_name": lock.dataset_name, "split": split,
                       "image_sha256": sha, "image_path": m["member"], "split_lock_id": lock.membership_hash}
                if mode == "ground_truth":
                    boxes = [(b, None, None) for b in gt_boxes]
                else:
                    r = model.predict(im, conf=conf, imgsz=imgsz, verbose=False)[0]
                    dets = [(xy, float(s)) for xy, k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                                               r.boxes.conf.tolist()) if int(k) == WBC_CLASS_ID]
                    match = _one_to_one([d[0] for d in dets], gt_boxes)
                    boxes = [(d[0], d[1], match.get(i)) for i, d in enumerate(dets)]
                for box, score, gt_idx in boxes:
                    info = dict(det_info, class_id=WBC_CLASS_ID, class_name="WBC", confidence=score) if model else None
                    try:
                        patch, rec = extractor.extract_patch(im, box, src, patch_source=mode, detector_info=info)
                        extractor.save_patch(patch, rec, out_dir)
                    except PatchExtractionError as exc:
                        errors.append({"record_id": rid, "box": json.dumps(box), "error": str(exc)})
                        continue
                    d = rec.to_dict()
                    d["patch_path"] = Path(rec.patch_path).relative_to(out_dir).as_posix()
                    d["patch_file_sha256"] = hashlib.sha256((out_dir / d["patch_path"]).read_bytes()).hexdigest()
                    if mode == "detector_prediction":
                        d["matched_gt_box_xyxy"] = gt_boxes[gt_idx] if gt_idx is not None else None
                        c["matched_gt" if gt_idx is not None else "unmatched"] += 1
                    out.write(json.dumps(d, sort_keys=True) + "\n")
                    c["patches"] += 1
    summary = {"mode": mode, "membership_hash": lock.membership_hash, "splits": splits, "counts": counts,
               "errors": errors, "detector": det_info or None, "conf": conf if model else None,
               "patch_config": vars(extractor.config)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary
