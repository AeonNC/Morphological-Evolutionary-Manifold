#!/usr/bin/env python
"""Layer 13A negative control: can image statistics alone separate AML from control patients?

Research Use Only. Pre-registered in docs/DECISIONS.md (2026-11-19 13:30 UTC) before computing.

Scientific question: 13A found complete patient-level separation (AUROC 1.00) of RUNX1::RUNX1T1
AML vs controls (MLL-Helmholtz) using the frozen classifier's suspicious-cell fraction. If cases and
controls were acquired differently (time, scanner settings, staining batch), simple image statistics
that carry no cell-morphology information could separate them too, which would weaken the morphology
interpretation of 13A.

Feature groups (per image, then averaged per patient; no model, no training data, no MLL23 access):
  * ACQUISITION (primary): border-strip RGB mean/std (outer 10 % of the image, mostly background),
    focus (variance of a 3x3 Laplacian on grey), image height and width.
  * COLOUR (secondary): whole-image RGB mean/std, 8-bin HSV histograms, grey 5/50/95th percentiles.
    Whole-image colour also reflects cell morphology and staining of the cells themselves, so a high
    AUROC here is NOT evidence of an artefact; it is reported for completeness.

Evaluation mirrors 13A's secondary analysis: standardised logistic regression (C = 1.0), stratified
5-fold patient CV, seeds 0-4; patient bootstrap CI on seed 0. Same patients and the same overlap
exclusions as 13A (``overlap_flagged.json`` from the 13A run).

Limitations: border strips can contain red cells or neighbouring cells, so "acquisition" features are
mostly, not purely, non-morphological; one laboratory, one AML subtype.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
log = logging.getLogger("l13_negctrl")


def laplacian_var(grey: np.ndarray) -> float:
    g = grey.astype(np.float64)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def border_mask(h: int, w: int, frac: float = 0.10) -> np.ndarray:
    bh, bw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    m = np.zeros((h, w), dtype=bool)
    m[:bh, :] = m[-bh:, :] = True
    m[:, :bw] = m[:, -bw:] = True
    return m


def image_features(rgb: np.ndarray) -> dict:
    """rgb: HxWx3 uint8. Returns acquisition and colour feature dicts (flat, float)."""
    h, w, _ = rgb.shape
    x = rgb.astype(np.float64)
    grey = x.mean(axis=2)
    b = border_mask(h, w)
    acq = {f"border_{c}_mean": float(x[..., i][b].mean()) for i, c in enumerate("rgb")}
    acq.update({f"border_{c}_std": float(x[..., i][b].std()) for i, c in enumerate("rgb")})
    acq.update({"focus_laplacian_var": laplacian_var(grey), "height": float(h), "width": float(w)})
    col = {f"img_{c}_mean": float(x[..., i].mean()) for i, c in enumerate("rgb")}
    col.update({f"img_{c}_std": float(x[..., i].std()) for i, c in enumerate("rgb")})
    from PIL import Image
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"))
    for i, c in enumerate("hsv"):
        hist, _ = np.histogram(hsv[..., i], bins=8, range=(0, 256))
        col.update({f"hsv_{c}_bin{k}": float(v) / hist.sum() for k, v in enumerate(hist)})
    for q in (5, 50, 95):
        col[f"grey_p{q}"] = float(np.percentile(grey, q))
    return {"acquisition": acq, "colour": col}


def cv_auc(X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    aucs, oof0 = [], None
    for seed in range(5):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y, oof)))
        oof0 = oof if oof0 is None else oof0
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            boot.append(roc_auc_score(y[i], oof0[i]))
    return {"per_seed": aucs, "mean": float(np.mean(aucs)), "sd": float(np.std(aucs)),
            "ci95_patient_bootstrap_seed0": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def reading(mean_auc: float) -> str:
    """Pre-registered reading of the primary (acquisition) AUROC."""
    if mean_auc >= 0.90:
        return "acquisition statistics alone separate the groups: the 13A morphology interpretation is weakened"
    if mean_auc <= 0.70:
        return "acquisition statistics alone do not separate the groups well: no evidence of an acquisition artefact"
    return "partial separation by acquisition statistics: an acquisition contribution cannot be excluded"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--helmholtz-root", required=True, help="folder that contains data/<entity>/<patient>/")
    ap.add_argument("--flagged", required=True, help="overlap_flagged.json from the 13A run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--entities", nargs="+", default=["control", "RUNX1_RUNX1T1"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from PIL import Image
    root = Path(a.helmholtz_root)
    data = root / "data" if (root / "data").is_dir() else next(root.rglob("data"))
    flagged = {d["file"] for d in json.loads(Path(a.flagged).read_text())}
    feats: dict = {}
    n_img, n_skip_flag, n_bad = 0, 0, 0
    for ent in a.entities:
        for pdir in sorted((data / ent).iterdir()):
            if not pdir.is_dir():
                continue
            pid = f"{ent}/{pdir.name}"
            for f in sorted(pdir.rglob("*")):
                if f.suffix.lower() not in EXTS or f.name.startswith("."):
                    continue
                if str(f.relative_to(data)) in flagged:
                    n_skip_flag += 1
                    continue
                try:
                    rgb = np.asarray(Image.open(f).convert("RGB"))
                except Exception:  # noqa: BLE001 - counted, file excluded (13A excluded the same files)
                    n_bad += 1
                    continue
                feats.setdefault(pid, []).append(image_features(rgb))
                n_img += 1
    pats = sorted(feats)
    y = np.array([0 if p.startswith("control/") else 1 for p in pats])
    log.info("patients %d (AML %d), images %d, overlap-excluded %d, undecodable %d",
             len(pats), int(y.sum()), n_img, n_skip_flag, n_bad)
    res = {"disclaimer": "Research Use Only.", "protocol": "docs/DECISIONS.md 2026-11-19 13:30 UTC",
           "created_at": datetime.now(timezone.utc).isoformat(), "n_patients": len(pats), "n_aml": int(y.sum()),
           "n_control": int((1 - y).sum()), "n_images": n_img, "n_overlap_excluded": n_skip_flag,
           "n_undecodable": n_bad, "groups": {}}
    for grp in ("acquisition", "colour"):
        keys = sorted(feats[pats[0]][0][grp])
        X = np.array([[np.mean([im[grp][k] for im in feats[p]]) for k in keys] for p in pats])
        r = cv_auc(X, y)
        r["features"] = keys
        res["groups"][grp] = r
    res["primary_reading"] = reading(res["groups"]["acquisition"]["mean"])
    res["comparison_13A"] = "13A suspicious-cell fraction AUROC 1.00; composition logistic regression CV AUROC 1.00"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "layer13_negative_control.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()
