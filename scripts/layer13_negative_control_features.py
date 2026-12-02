#!/usr/bin/env python
"""Exploratory follow-up to the 13A negative control (specified in DECISIONS 2026-11-19 13:35 UTC
before computing): per-feature patient-level AUROC of each acquisition feature, and image-size
counts per group. Research Use Only. Reuses image_features() from layer13_negative_control.py."""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from layer13_negative_control import EXTS, image_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--helmholtz-root", required=True); ap.add_argument("--flagged", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    root = Path(a.helmholtz_root)
    data = root / "data" if (root / "data").is_dir() else next(root.rglob("data"))
    flagged = {d["file"] for d in json.loads(Path(a.flagged).read_text())}
    per_pat, sizes = {}, {"control": Counter(), "RUNX1_RUNX1T1": Counter()}
    for ent in ("control", "RUNX1_RUNX1T1"):
        for pdir in sorted(p for p in (data / ent).iterdir() if p.is_dir()):
            for f in sorted(pdir.rglob("*")):
                if f.suffix.lower() not in EXTS or f.name.startswith(".") or str(f.relative_to(data)) in flagged:
                    continue
                rgb = np.asarray(Image.open(f).convert("RGB"))
                sizes[ent][f"{rgb.shape[0]}x{rgb.shape[1]}"] += 1
                per_pat.setdefault(f"{ent}/{pdir.name}", []).append(image_features(rgb)["acquisition"])
    pats = sorted(per_pat); y = np.array([0 if p.startswith("control/") else 1 for p in pats])
    keys = sorted(per_pat[pats[0]][0])
    res = {"disclaimer": "Research Use Only. Exploratory.", "protocol": "docs/DECISIONS.md 2026-11-19 13:35 UTC",
           "image_sizes_by_group": {k: dict(v.most_common(10)) for k, v in sizes.items()}, "per_feature": {}}
    for k in keys:
        v = np.array([np.mean([im[k] for im in per_pat[p]]) for p in pats])
        auc = float(roc_auc_score(y, v))
        res["per_feature"][k] = {"auroc_raw": auc, "auroc_direction_free": max(auc, 1 - auc),
                                 "control_median": float(np.median(v[y == 0])), "aml_median": float(np.median(v[y == 1]))}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "layer13_negative_control_features.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
