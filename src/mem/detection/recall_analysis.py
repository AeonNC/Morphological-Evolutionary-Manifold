"""Detector recall / missed-cell analysis on the locked validation partition.

Runs the selected checkpoint over every locked val image, matches predictions
to ground truth one-to-one within each image (``compute_selection_bias_report``)
and writes:

* ``val_recall_report.json`` - recall overall and per class at the stated
  confidence and IoU thresholds, plus every missed ground-truth box;
* ``val_missed_wbc/`` - crops of missed WBCs for visual review.

This bounds what any downstream detector-crop experiment can see: a WBC the
detector misses never reaches patch extraction or anomaly scoring. Uses val
only; the test partition is not touched.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List

from mem.detection.membership_lock import MembershipLock
from mem.detection.selection_bias import compute_selection_bias_report
from mem.detection.yolo_dataset import TXL_PBC_NAMES, _label_member


def yolo_label_to_xyxy(line: str, width: int, height: int) -> Dict[str, Any]:
    c, xc, yc, w, h = line.split()
    xc, yc, w, h = float(xc) * width, float(yc) * height, float(w) * width, float(h) * height
    return {"class_id": int(c), "bbox_xyxy": [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]}


def analyse_val_recall(
    lock: MembershipLock,
    archive: Path,
    checkpoint: Path,
    out_dir: Path,
    *,
    conf: float = 0.25,
    iou_threshold: float = 0.5,
    imgsz: int = 640,
    yolo_factory: Callable[[str], Any] = None,
    names: List[str] = TXL_PBC_NAMES,
) -> Dict[str, Any]:
    from PIL import Image

    if yolo_factory is None:
        from ultralytics import YOLO as yolo_factory  # noqa: N813
    lock.verify(require_approval=True)
    out_dir = Path(out_dir)
    (out_dir / "val_missed_wbc").mkdir(parents=True, exist_ok=False)
    model = yolo_factory(str(checkpoint))
    preds: List[Dict[str, Any]] = []
    gts: List[Dict[str, Any]] = []
    images: Dict[str, Any] = {}
    with zipfile.ZipFile(archive) as z:
        for rid in lock.ids("val"):
            m = lock.members[rid]
            data = z.read(m["member"])
            im = Image.open(io.BytesIO(data)).convert("RGB")
            images[rid] = im
            seen = set()
            for line in z.read(_label_member(m["member"])).decode().splitlines():
                if not line.strip() or line.strip() in seen:  # exact duplicate label rows counted once
                    continue
                seen.add(line.strip())
                g = yolo_label_to_xyxy(line, *im.size)
                g.update(record_id=rid, class_name=names[g["class_id"]])
                gts.append(g)
            res = model.predict(im, conf=conf, imgsz=imgsz, verbose=False)[0]
            for xyxy, c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                preds.append({"record_id": rid, "class_id": int(c), "bbox_xyxy": xyxy, "confidence": float(s)})
    rep = compute_selection_bias_report(preds, gts, experiment_kind="detector_crop", iou_threshold=iou_threshold)
    for k, mc in enumerate(c for c in rep.missed_cells if c.class_name == "WBC"):
        x1, y1, x2, y2 = mc.bbox_xyxy
        images[mc.record_id].crop((int(x1), int(y1), int(x2), int(y2))).save(
            out_dir / "val_missed_wbc" / f"{k:03d}_{mc.record_id.split(':')[1]}.png")
    report = {
        "split": "val", "checkpoint": str(checkpoint), "conf": conf, "iou_threshold": iou_threshold,
        "matching": "same image, same class, one-to-one greedy by IoU",
        "n_images": len(lock.ids("val")), "n_predictions": len(preds),
        **rep.to_dict(),
    }
    (out_dir / "val_recall_report.json").write_text(json.dumps(report, indent=1))
    return report
