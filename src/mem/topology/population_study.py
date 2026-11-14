"""Layer 08 study: do embedding-topology descriptors track known bag diversity
beyond simple baselines?

Inputs are the dumped outputs of one finished classifier run
(``outputs_train.npz`` for fitting scaler+PCA only, ``outputs_val.npz`` as the
cell pool). For each synthetic bag (see :mod:`mem.topology.synthetic_bags`):

* ground truth: Shannon entropy and richness of the bag's TRUE cell types;
* baseline B1 "classify then count": entropy of the classifier's predicted labels;
* baseline B2: embedding dispersion (mean distance to centroid, PCA space);
* topology T: H0/H1 persistence entropy, total H0 persistence, kNN-graph
  modularity (``TopologyPipeline``, Vietoris-Rips via gudhi).

Questions, each answered with numbers (no pass threshold is assumed true):
Q1 Spearman rho of each descriptor with true entropy (bootstrap CI over bags);
Q2 cross-validated R^2 for true entropy: B1, B1+B2, B1+B2+T (does T add?);
Q3 split-half reliability of each descriptor (two disjoint random halves);
Q4 bag-size confound: rho of each descriptor with n among bags with equal k.

Bags share cells, so bag-level CIs are optimistic; the cell pool is
image-level (no patient ids); MLL23 is a single source, so source/stain
confounding cannot be tested here. Research Use Only.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from mem.topology.synthetic_bags import SyntheticBag, shannon_entropy

TDA_KEYS = ("h0_entropy", "h1_entropy", "total_persistence", "graph_modularity")


def fit_projection(train_emb: np.ndarray, n_components: int = 20):
    """StandardScaler + PCA fitted on TRAIN embeddings only; returns a transform."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(train_emb)
    pca = PCA(n_components=n_components, random_state=0).fit(sc.transform(train_emb))
    return lambda x: pca.transform(sc.transform(x)), float(pca.explained_variance_ratio_.sum())


def dispersion(x: np.ndarray) -> float:
    return float(np.linalg.norm(x - x.mean(0), axis=1).mean())


def describe(z: np.ndarray, pred: np.ndarray, tda: Optional[Callable[[np.ndarray], Dict[str, Any]]]) -> Dict[str, float]:
    d = {"pred_entropy": shannon_entropy(np.bincount(pred)), "dispersion": dispersion(z)}
    if tda is not None:
        r = tda(z)
        if r.get("status") != "OK":
            raise RuntimeError(f"topology failed: {r.get('error')}")
        d.update({k: float(r["metrics"][k]) for k in TDA_KEYS})
    return d


def run_bags(bags: Sequence[SyntheticBag], z: np.ndarray, labels: np.ndarray, pred: np.ndarray, *,
             tda=None, seed: int = 0) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for b in bags:
        t0 = time.monotonic()
        idx = b.indices
        y = labels[idx]
        row = {"bag_id": b.bag_id, **b.design, "true_entropy": shannon_entropy(np.bincount(y)),
               "true_richness": int(len(set(y.tolist()))), "is_synthetic": True}
        row.update(describe(z[idx], pred[idx], tda))
        perm = rng.permutation(len(idx))
        h = len(idx) // 2
        for tag, part in (("A", idx[perm[:h]]), ("B", idx[perm[h:2 * h]])):
            row.update({f"{k}__{tag}": v for k, v in describe(z[part], pred[part], tda).items()})
        row["seconds"] = time.monotonic() - t0
        rows.append(row)
    return rows


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr

    r = spearmanr(a, b).correlation
    return float(r) if r == r else float("nan")


def analyse(rows: List[Dict[str, Any]], descriptors: Sequence[str], *, n_boot: int = 1000,
            seed: int = 0) -> Dict[str, Any]:
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_score

    rng = np.random.default_rng(seed)
    y = np.array([r["true_entropy"] for r in rows])
    out: Dict[str, Any] = {"n_bags": len(rows), "q1_spearman_vs_true_entropy": {},
                           "q3_split_half_spearman": {}, "q4_size_confound_spearman": {}}
    for d in descriptors:
        x = np.array([r[d] for r in rows])
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(rows), len(rows))
            boots.append(_spearman(x[i], y[i]))
        out["q1_spearman_vs_true_entropy"][d] = {"rho": _spearman(x, y),
                                                 "ci95": [float(np.nanpercentile(boots, 2.5)),
                                                          float(np.nanpercentile(boots, 97.5))]}
        out["q3_split_half_spearman"][d] = _spearman([r[f"{d}__A"] for r in rows], [r[f"{d}__B"] for r in rows])
        per_k = {}
        for k in sorted({r["k"] for r in rows}):
            sub = [r for r in rows if r["k"] == k]
            if len({r["n"] for r in sub}) > 1:
                per_k[str(k)] = _spearman([r[d] for r in sub], [r["n"] for r in sub])
        out["q4_size_confound_spearman"][d] = per_k
    sets = {"B1_pred_entropy": ["pred_entropy"], "B1+B2_dispersion": ["pred_entropy", "dispersion"]}
    tda = [d for d in descriptors if d in TDA_KEYS]
    if tda:
        sets["B1+B2+T_topology"] = ["pred_entropy", "dispersion", *tda]
        sets["T_only"] = tda
    cv = KFold(5, shuffle=True, random_state=seed)
    out["q2_cv_r2"] = {}
    for name, cols in sets.items():
        X = np.array([[r[c] for c in cols] for r in rows])
        s = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")
        out["q2_cv_r2"][name] = {"mean": float(s.mean()), "folds": [float(v) for v in s]}
    return out
