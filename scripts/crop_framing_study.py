"""How should a detected WBC be cropped so the classifier sees it framed like its training images?

On MLL23 val images (single-cell images, so the detector should find one WBC each):
1. Detect the WBC; record box size relative to the image (how training images frame the cell).
2. Classify the native image (the training framing) and detector crops at several margins.
3. Choose the margin on the first half of the sampled images (by agreement with the true label,
   balanced accuracy), report the second half. Native-image accuracy is the ceiling.
Val only (never test). Research Use Only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.app.review_app import load_config, policy_from_json  # noqa: E402
from mem.app.review_assistant import SmearReviewPipeline, square_crop_box  # noqa: E402
from mem.data.locked_image_dataset import LockedImageDataset  # noqa: E402
from mem.detection.membership_lock import MembershipLock  # noqa: E402


def bal_acc(y, p, k):
    r = [np.mean(p[y == c] == c) for c in range(k) if np.any(y == c)]
    return float(np.mean(r))


ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--lock", required=True)
ap.add_argument("--data-root", required=True)
ap.add_argument("--per-class", type=int, default=20)
ap.add_argument("--margins", default="0.15,0.5,1.0,1.5,2.0,3.0")
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = load_config(a.config)
pipe = SmearReviewPipeline(Path(cfg["detector_weights"]), Path(cfg["classifier_run_dir"]),
                           Path(cfg["calibration_json"]),
                           policy_from_json(cfg["review_policy_json"], []), device=cfg.get("device"))
lock = MembershipLock.load(Path(a.lock))
names = sorted({m["label"] for m in lock.members.values()})
if names != pipe.names:
    raise SystemExit("class order differs between lock and classifier")
ds = LockedImageDataset(lock, "val", Path(a.data_root), {n: i for i, n in enumerate(names)})
rng = np.random.default_rng(0)
idx = []
for c in range(len(names)):
    pool = [i for i, y in enumerate(ds.labels) if y == c]
    idx += list(rng.choice(pool, size=min(a.per_class, len(pool)), replace=False))
idx = sorted(int(i) for i in idx)
margins = [float(m) for m in a.margins.split(",")]

from PIL import Image  # noqa: E402

rows = []
for i in idx:
    img = Image.open(ds.paths[i]).convert("RGB")
    dets = pipe.detect(img)
    row = {"i": i, "y": int(ds.labels[i]), "n_det": len(dets), "w": img.width, "h": img.height}
    ims = [img]
    if dets:
        bbox, conf = max(dets, key=lambda d: d[1])
        row.update(det_conf=conf, box_frac=max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(img.width, img.height))
        boxes = [square_crop_box(bbox, img.width, img.height, m) for m in margins]
        ims += [img.crop(b) for b in boxes]
        # a crop is "clipped" when the image edge cut it, i.e. it is no longer the requested framing
        row["clipped"] = [bool(b[0] == 0 or b[1] == 0 or b[2] == img.width or b[3] == img.height) for b in boxes]
    pr = pipe.classify(ims)
    row["native"] = int(pr[0].argmax())
    row["crops"] = [int(p.argmax()) for p in pr[1:]] if dets else None
    rows.append(row)

half = len(rows) // 2
A, B = rows[::2], rows[1::2]
k = len(names)


def score(rs, j):
    rs = [r for r in rs if r["crops"]]
    y = np.array([r["y"] for r in rs])
    p = np.array([r["native"] if j is None else r["crops"][j] for r in rs])
    return bal_acc(y, p, k), float(np.mean(p == y)), len(rs)


fitA = {str(m): score(A, j) for j, m in enumerate(margins)}
best_j = max(range(len(margins)), key=lambda j: fitA[str(margins[j])][0])
res = {
    "n_images": len(rows), "per_class": a.per_class,
    "detected_exactly_one": float(np.mean([r["n_det"] == 1 for r in rows])),
    "detected_none": float(np.mean([r["n_det"] == 0 for r in rows])),
    "box_frac_median": float(np.median([r["box_frac"] for r in rows if r.get("box_frac")])),
    "matched_margin_from_training_framing": float(1 / np.median([r["box_frac"] for r in rows if r.get("box_frac")]) - 1),
    "clipped_fraction_by_margin": {str(m): float(np.mean([r["clipped"][j] for r in rows if r.get("clipped")]))
                                   for j, m in enumerate(margins)},
    "half_A_choice": {"bal_acc_by_margin": fitA, "native": score(A, None)},
    "chosen_margin": margins[best_j],
    "half_B_report": {"chosen_margin": score(B, best_j), "native": score(B, None),
                      "default_0.15": score(B, margins.index(0.15)) if 0.15 in margins else None},
    "note": "score tuples are (balanced accuracy, accuracy, n with a detection). MLL23 single-cell val images, "
            "class-balanced sample; not a smear-level evaluation. Research Use Only.",
}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({**res, "rows": rows}, indent=1))
print(json.dumps(res, indent=1))
