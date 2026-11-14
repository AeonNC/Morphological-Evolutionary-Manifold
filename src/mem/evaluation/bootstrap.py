"""Bootstrap CIs for classification metrics on dumped val outputs.

Resampling unit: val IMAGE, stratified by true class (each class resampled
with replacement to its own size), so rare classes are always present.
MLL23 has no patient ids, so these intervals ignore patient/slide
clustering and are narrower than patient-level intervals would be.

Paired comparison: both models are evaluated on the SAME resampled image
indices, so the CI of the difference accounts for their shared test set.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def metrics(y: np.ndarray, p: np.ndarray, k: int) -> Dict[str, float]:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    sup, pred_tot, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    present = sup > 0
    rec = np.divide(tp, sup, out=np.zeros(k), where=present)
    prec = np.divide(tp, pred_tot, out=np.zeros(k), where=pred_tot > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "balanced_accuracy": float(rec[present].mean()),
            "macro_f1": float(f1[present].mean())}


def stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(idx, size=idx.size, replace=True)
                           for idx in (np.flatnonzero(y == c) for c in np.unique(y))])


def bootstrap(y: np.ndarray, preds: Dict[str, np.ndarray], k: int, *, n_boot: int = 2000, seed: int = 0,
              pairs: Sequence[tuple] = ()) -> Dict[str, Dict]:
    rng = np.random.default_rng(seed)
    names = ("accuracy", "balanced_accuracy", "macro_f1")
    draws = {m: {n: [] for n in names} for m in preds}
    diffs = {f"{a} - {b}": {n: [] for n in names} for a, b in pairs}
    for _ in range(n_boot):
        i = stratified_indices(y, rng)
        cur = {m: metrics(y[i], p[i], k) for m, p in preds.items()}
        for m in preds:
            for n in names:
                draws[m][n].append(cur[m][n])
        for a, b in pairs:
            for n in names:
                diffs[f"{a} - {b}"][n].append(cur[a][n] - cur[b][n])

    def summ(point, arr):
        arr = np.asarray(arr)
        return {"point": point, "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}

    out = {"models": {}, "paired_differences": {}, "n_boot": n_boot, "unit": "image, class-stratified"}
    for m, p in preds.items():
        pt = metrics(y, p, k)
        out["models"][m] = {n: summ(pt[n], draws[m][n]) for n in names}
    for a, b in pairs:
        pa, pb = metrics(y, preds[a], k), metrics(y, preds[b], k)
        key = f"{a} - {b}"
        out["paired_differences"][key] = {}
        for n in names:
            s = summ(pa[n] - pb[n], diffs[key][n])
            s["fraction_draws_le_0"] = float(np.mean(np.asarray(diffs[key][n]) <= 0))
            out["paired_differences"][key][n] = s
    return out
