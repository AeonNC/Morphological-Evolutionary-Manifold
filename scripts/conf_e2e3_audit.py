#!/usr/bin/env python
"""Conference audit E2/E3 on the 13A cohort (MLL-Helmholtz / AML_Hehr: RUNX1::RUNX1T1 AML vs controls).

Research Use Only. Pre-registered in docs/DECISIONS.md (2026-11-21, "Conference audit E2/E3") before computing.

E2 (masked statistics): does the non-learned separability found in E1 (acquisition AUROC 0.990) come from
    the central white cell or from everything around it?  Per image, the central cell is segmented with a
    fixed rule (no learning): Otsu threshold on HSV saturation, connected component containing the image
    centre (else the largest component touching the central 50 % box), holes filled.  Features:
      * interior : RGB mean/std, 8-bin HSV histograms, grey 5/50/95th percentiles inside the mask, mask area fraction
      * background: the same statistics outside the mask dilated by 3 px
    Images whose mask fails (no component, or area < 1 % or > 90 % of the image) are excluded from E2 and counted.
E3 (stain normalisation): recompute the E1 groups (acquisition, colour) and the E2 groups after Reinhard and
    after Macenko normalisation, using the SAME reference fitted for the MLL23 stain ablation (500 MLL23 training
    images, seed 42; runs/layer06_stain/stain_{method}.json).  No reference is fitted on this cohort.

Evaluation for every (condition, group): patient means, standardised logistic regression (C = 1), stratified
5-fold patient CV, seeds 0-4, patient bootstrap CI on seed 0 (cv_auc() from layer13_negative_control.py, identical
to E1).  Same patients and overlap exclusions as 13A/E1.

Limitations: the mask is a heuristic (not validated by a pathologist); "background" contains red cells and
neighbouring cells, so a high background AUROC is consistent with acquisition differences OR non-leukaemic blood
differences (e.g. red-cell density); one laboratory, one AML subtype; controls are stem-cell donors.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from layer13_negative_control import EXTS, cv_auc, image_features  # noqa: E402
from stain_ablation_cache import macenko_tf, reinhard_tf  # noqa: E402

log = logging.getLogger("conf_e2e3")
CONDITIONS = ("raw", "reinhard", "macenko")
_REFS: dict = {}


def otsu(v: np.ndarray) -> float:
    hist, edges = np.histogram(v, bins=256, range=(0, 256))
    p = hist.astype(np.float64) / max(1, hist.sum())
    w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w - mu) ** 2 / (w * (1 - w))
    sb[~np.isfinite(sb)] = 0
    return float(np.argmax(sb))


def cell_mask(rgb: np.ndarray):
    """Fixed, non-learned mask of the central cell. Returns bool mask or None if the rule fails."""
    from PIL import Image
    from scipy import ndimage as ndi
    h, w, _ = rgb.shape
    sat = np.asarray(Image.fromarray(rgb).convert("HSV"))[..., 1].astype(np.float64)
    fg = sat > otsu(sat)
    lab, n = ndi.label(fg)
    if n == 0:
        return None
    c = lab[h // 2, w // 2]
    if c == 0:
        box = lab[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        ids = np.unique(box[box > 0])
        if len(ids) == 0:
            return None
        sizes = ndi.sum(np.ones_like(lab), lab, ids)
        c = ids[int(np.argmax(sizes))]
    m = ndi.binary_fill_holes(lab == c)
    a = m.mean()
    if a < 0.01 or a > 0.90:
        return None
    return m


def region_stats(rgb: np.ndarray, m: np.ndarray, prefix: str) -> dict:
    from PIL import Image
    x = rgb.astype(np.float64)[m]
    grey = x.mean(1)
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"))[m]
    f = {f"{prefix}_{c}_mean": float(x[:, i].mean()) for i, c in enumerate("rgb")}
    f.update({f"{prefix}_{c}_std": float(x[:, i].std()) for i, c in enumerate("rgb")})
    for i, c in enumerate("hsv"):
        hist, _ = np.histogram(hsv[:, i], bins=8, range=(0, 256))
        f.update({f"{prefix}_hsv_{c}_bin{k}": float(v) / max(1, hist.sum()) for k, v in enumerate(hist)})
    for q in (5, 50, 95):
        f[f"{prefix}_grey_p{q}"] = float(np.percentile(grey, q))
    return f


def masked_features(rgb: np.ndarray):
    from scipy import ndimage as ndi
    m = cell_mask(rgb)
    if m is None:
        return None
    bg = ~ndi.binary_dilation(m, iterations=3)
    if bg.sum() < 50:
        return None
    inner = region_stats(rgb, m, "in"); inner["in_area_frac"] = float(m.mean())
    return {"interior": inner, "background": region_stats(rgb, bg, "bg")}


def _init(refs):
    _REFS.update(refs)


def process(path: str):
    """All conditions for one image. Returns {condition: {group: features}} or an error marker."""
    from PIL import Image
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
    except Exception:  # noqa: BLE001 - counted; 13A excluded the same files
        return None
    out, fails = {}, {}
    for cond in CONDITIONS:
        if cond == "raw":
            im, ok = rgb, True
        elif cond == "reinhard":
            im, ok = reinhard_tf(rgb, _REFS["reinhard"])
        else:
            im, ok = macenko_tf(rgb, _REFS["macenko"])
        g = image_features(im)
        mf = masked_features(im)
        if mf is not None:
            g.update(mf)
        out[cond] = g
        fails[cond] = {"norm_fallback": not ok, "mask_failed": mf is None}
    return out, fails


def reading(auc: float) -> str:
    if auc >= 0.90:
        return "separates the groups (>= 0.90)"
    if auc <= 0.70:
        return "does not separate the groups well (<= 0.70)"
    return "partial separation (0.70-0.90)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--helmholtz-root", required=True)
    ap.add_argument("--flagged", required=True, help="overlap_flagged.json from the 13A run")
    ap.add_argument("--stain-refs", required=True, help="folder with stain_reinhard.json and stain_macenko.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--entities", nargs="+", default=["control", "RUNX1_RUNX1T1"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    refs = {m: json.loads((Path(a.stain_refs) / f"stain_{m}.json").read_text())["reference"] for m in ("reinhard", "macenko")}
    root = Path(a.helmholtz_root)
    data = root / "data" if (root / "data").is_dir() else next(root.rglob("data"))
    flagged = {d["file"] for d in json.loads(Path(a.flagged).read_text())}
    files, n_skip = [], 0
    for ent in a.entities:
        for pdir in sorted(p for p in (data / ent).iterdir() if p.is_dir()):
            for f in sorted(pdir.rglob("*")):
                if f.suffix.lower() not in EXTS or f.name.startswith("."):
                    continue
                if str(f.relative_to(data)) in flagged:
                    n_skip += 1; continue
                files.append((f"{ent}/{pdir.name}", str(f)))
    log.info("images to process %d (overlap-excluded %d)", len(files), n_skip)
    feats = {c: {} for c in CONDITIONS}
    counts = {c: {"norm_fallback": 0, "mask_failed": 0} for c in CONDITIONS}
    n_bad = 0
    with Pool(a.workers, initializer=_init, initargs=(refs,)) as pool:
        for i, r in enumerate(pool.imap(process, [p for _, p in files], chunksize=64)):
            if i % 2000 == 0:
                log.info("processed %d / %d", i, len(files))
            if r is None:
                n_bad += 1; continue
            out, fails = r
            pid = files[i][0]
            for c in CONDITIONS:
                feats[c].setdefault(pid, []).append(out[c])
                for k, v in fails[c].items():
                    counts[c][k] += int(v)
    pats = sorted(feats["raw"])
    y = np.array([0 if p.startswith("control/") else 1 for p in pats])
    res = {"disclaimer": "Research Use Only.", "protocol": "docs/DECISIONS.md 2026-11-21 Conference audit E2/E3",
           "created_at": datetime.now(timezone.utc).isoformat(), "n_patients": len(pats), "n_aml": int(y.sum()),
           "n_control": int((1 - y).sum()), "n_images": len(files) - n_bad, "n_overlap_excluded": n_skip,
           "n_undecodable": n_bad, "per_condition_counts": counts, "stain_reference": "runs/layer06_stain/stain_*.json (MLL23 train, n=500, seed 42)",
           "results": {}}
    for c in CONDITIONS:
        res["results"][c] = {}
        for grp in ("acquisition", "colour", "interior", "background"):
            per_p = {p: [im[grp] for im in feats[c][p] if grp in im] for p in pats}
            if any(len(v) == 0 for v in per_p.values()):
                res["results"][c][grp] = {"error": "a patient has no image with this group"}; continue
            keys = sorted(per_p[pats[0]][0])
            X = np.array([[np.mean([im[k] for im in per_p[p]]) for k in keys] for p in pats])
            r = cv_auc(X, y)
            r["n_features"] = len(keys); r["reading"] = reading(r["mean"])
            r["images_used"] = int(sum(len(v) for v in per_p.values()))
            res["results"][c][grp] = r
            log.info("%-9s %-12s AUROC %.3f +/- %.3f", c, grp, r["mean"], r["sd"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "conf_e2e3_audit.json").write_text(json.dumps(res, indent=1))
    print("E2E3_SUMMARY")
    for c in CONDITIONS:
        for grp, r in res["results"][c].items():
            if "mean" in r:
                print(f"{c:9s} {grp:12s} {r['mean']:.3f} ± {r['sd']:.3f}  CI {r['ci95_patient_bootstrap_seed0'][0]:.3f}-{r['ci95_patient_bootstrap_seed0'][1]:.3f}  {r['reading']}")
    print("counts", json.dumps(counts), "undecodable", n_bad)


if __name__ == "__main__":
    main()
