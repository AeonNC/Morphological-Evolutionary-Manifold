"""Layer 09: simulated MRD-style rare-cell screening benchmark (MLL23).

Simulated, research-only screening of rare *target cell types* among
*reference cell types*. "Target" is a cell-type label from MLL23; it does not
mean malignant, and a high score is not a diagnosis. Not clinical MRD.

Protocol pieces (all pure functions, tested on synthetic data):
* detectors are fitted on TRAIN-partition reference-type cells only;
* val is split into a threshold half and an assessment half (hash-ordered,
  stratified by target/reference); thresholds come from the threshold half;
* cell-level metrics: AUROC, AUPRC, TPR at fixed FPR, false positives per
  10,000 screened reference cells;
* bag-level alert probability under an explicit independence model:
  flagged = Binom(N(1-p), FPR) + Binom(Np, TPR); alert if flagged >= m.
  Cells in real specimens are not independent; this is a stated model.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def tpr_at_fpr(scores: np.ndarray, is_target: np.ndarray, fpr: float) -> Dict[str, float]:
    """Threshold = (1-fpr) quantile of reference scores (higher = more anomalous)."""
    ref = np.sort(scores[~is_target])
    if ref.size == 0 or is_target.sum() == 0:
        raise ValueError("need both reference and target cells")
    thr = float(np.quantile(ref, 1.0 - fpr, method="higher"))
    return {"threshold": thr, "target_fpr": fpr, "achieved_fpr": float((ref > thr).mean()),
            "tpr": float((scores[is_target] > thr).mean()), "n_ref": int(ref.size),
            "n_target": int(is_target.sum()),
            "fpr_resolvable": bool(ref.size * fpr >= 1.0)}


def apply_threshold(scores: np.ndarray, is_target: np.ndarray, thr: float) -> Dict[str, float]:
    ref, tgt = scores[~is_target], scores[is_target]
    fpr = float((ref > thr).mean())
    return {"threshold": thr, "fpr": fpr, "tpr": float((tgt > thr).mean()),
            "false_positives_per_10k_reference": 1e4 * fpr, "n_ref": int(ref.size), "n_target": int(tgt.size)}


def cell_level_metrics(scores: np.ndarray, is_target: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {"auroc": float(roc_auc_score(is_target, scores)),
            "auprc": float(average_precision_score(is_target, scores)),
            "auprc_chance": float(is_target.mean()), "n": int(len(scores))}


def bag_alert_probability(n_cells: int, prevalence: float, tpr: float, fpr: float, min_flagged: int) -> float:
    """P(at least ``min_flagged`` flagged cells) under the independence model."""
    from scipy.stats import binom

    n_t = int(round(n_cells * prevalence))
    n_r = n_cells - n_t
    # convolution of two binomials, truncated where the tail is negligible
    kmax = n_t + int(binom.ppf(1 - 1e-12, n_r, fpr)) + 1
    pt = binom.pmf(np.arange(n_t + 1), n_t, tpr)
    pr = binom.pmf(np.arange(kmax + 1), n_r, fpr)
    total = np.convolve(pt, pr)
    return float(total[min_flagged:].sum()) if min_flagged < total.size else 0.0


def screening_table(tpr: float, fpr: float, *, n_cells: int, prevalences: Sequence[float],
                    min_flagged: int) -> Dict[str, Dict[str, float]]:
    out = {}
    for p in [0.0, *prevalences]:
        out[f"{p:g}"] = {"expected_targets": n_cells * p, "expected_flagged_targets": n_cells * p * tpr,
                         "expected_flagged_reference": n_cells * (1 - p) * fpr,
                         "p_alert": bag_alert_probability(n_cells, p, tpr, fpr, min_flagged)}
    return out
