"""Layer 13 exploratory follow-ups P1-P4 (Research Use Only).

Specified in docs/DECISIONS.md (2026-11-18 15:45 UTC) before computing. CPU only; reads saved
predictions; never touches a test partition or a model.

    python scripts/layer13_posthoc.py --aml-probs runs/layer13_aml/cell_probs.npz \
        --cnmc-patients runs/layer13_cnmc/patient_eval_test.json --out runs/layer13_posthoc.json
"""
from __future__ import annotations

import argparse
import json
import logging
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

log = logging.getLogger("layer13_posthoc")

# Must match scripts/run_patient_level_aml.py and mem.app.case_analysis.SUSPICIOUS.
SUSPICIOUS = ("myeloblast", "promyelocyte_atypical", "hairy_cell", "lymphocyte_neoplastic")


def suspicious_mask(probs: np.ndarray, names: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    """Cell is 'suspicious' if its top class is in `classes` with probability >= 0.5 (13A definition)."""
    top, conf = probs.argmax(1), probs.max(1)
    idx = [names.index(c) for c in classes]
    return np.isin(top, idx) & (conf >= 0.5)


def choose_threshold(train_fractions: np.ndarray, train_y: np.ndarray, min_sens: float = 0.95) -> float:
    """Largest threshold t whose training-fold sensitivity (fraction >= t) is still >= min_sens.

    Design choice: a referral aid should rarely miss a leukaemia case, so sensitivity is fixed and
    specificity is whatever the data allow. Candidate thresholds are the observed AML fractions,
    so t sits exactly on a training case and the rule is reproducible.
    """
    pos = np.sort(train_fractions[train_y == 1])
    if pos.size == 0:
        raise ValueError("training fold has no AML patient")
    # allow floor((1-min_sens)*n_pos) misses; t is the next-smallest positive score
    k = int(np.floor((1.0 - min_sens) * pos.size))
    return float(pos[k])


def per_patient(mask: np.ndarray, patient: np.ndarray, ids: Sequence[str]) -> np.ndarray:
    return np.array([mask[patient == p].mean() for p in ids])


def p1_cell_count(mask, patient, ids, y, ns=(10, 25, 50, 100, 200), draws=200, seed=42) -> Dict:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(patient == p) for p in ids]
    out = {}
    for n in ns:
        aucs = []
        for _ in range(draws):
            f = [mask[rng.choice(g, size=min(n, g.size), replace=False)].mean() for g in groups]
            aucs.append(roc_auc_score(y, f))
        a = np.array(aucs)
        out[str(n)] = {"auc_median": float(np.median(a)),
                       "auc_p2_5": float(np.percentile(a, 2.5)), "auc_p97_5": float(np.percentile(a, 97.5)),
                       "fraction_of_draws_auc_1": float((a == 1.0).mean())}
    return out


def p2_nested_flag(frac, y, seeds=(0, 1, 2, 3, 4), min_sens=0.95) -> Dict:
    sens, spec, thr = [], [], []
    for s in seeds:
        pred = np.zeros_like(y)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(frac, y):
            t = choose_threshold(frac[tr], y[tr], min_sens)
            thr.append(t)
            pred[te] = (frac[te] >= t).astype(int)
        sens.append(float(pred[y == 1].mean()))
        spec.append(float(1 - pred[y == 0].mean()))
    return {"min_training_sensitivity": min_sens,
            "sensitivity_mean": float(np.mean(sens)), "sensitivity_sd": float(np.std(sens)),
            "specificity_mean": float(np.mean(spec)), "specificity_sd": float(np.std(spec)),
            "per_seed": [{"seed": s, "sensitivity": a, "specificity": b} for s, a, b in zip(seeds, sens, spec)],
            "fold_thresholds_min_max": [float(min(thr)), float(max(thr))],
            "threshold_all_patients": choose_threshold(frac, y, min_sens)}


def p3_drop_class(probs, names, patient, ids, y) -> Dict:
    out = {}
    for c in SUSPICIOUS:
        keep = [k for k in SUSPICIOUS if k != c]
        out[f"without_{c}"] = float(roc_auc_score(y, per_patient(suspicious_mask(probs, names, keep), patient, ids)))
    for c in SUSPICIOUS:
        out[f"only_{c}"] = float(roc_auc_score(y, per_patient(suspicious_mask(probs, names, [c]), patient, ids)))
    return out


def p4_cnmc(path: str, cut: float = 0.5) -> Dict:
    d = json.load(open(path))
    pp = d["per_patient"]
    yy = np.array([r["is_all"] for r in pp]); s = np.array([r["mean_p_all"] for r in pp])
    pred = (s >= cut).astype(int)
    return {"cut": cut, "n_all": int(yy.sum()), "n_normal": int((1 - yy).sum()),
            "sensitivity": float(pred[yy == 1].mean()), "specificity": float(1 - pred[yy == 0].mean()),
            "normal_mean_p_all_range": [float(s[yy == 0].min()), float(s[yy == 0].max())],
            "all_mean_p_all_range": [float(s[yy == 1].min()), float(s[yy == 1].max())]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aml-probs", required=True)
    ap.add_argument("--class-names", required=True, help="label_mapping.json of the Layer 11 model")
    ap.add_argument("--cnmc-patients", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    m = json.load(open(a.class_names))
    m = m.get("mapping", m) if isinstance(m, dict) else m
    names = [k for k, _ in sorted(m.items(), key=lambda kv: kv[1])] if isinstance(m, dict) else list(m)
    z = np.load(a.aml_probs, allow_pickle=True)
    probs, patient = z["probs"], z["patient"].astype(str)
    ids = sorted(set(patient))
    y = np.array([0 if p.startswith("control/") else 1 for p in ids])
    mask = suspicious_mask(probs, names, SUSPICIOUS)
    frac = per_patient(mask, patient, ids)

    # reproduce the pre-registered primary metric before anything else
    primary = float(roc_auc_score(y, frac))
    log.info("reproduced primary AUROC %.4f", primary)
    res = {"note": "Research Use Only. Exploratory follow-ups specified in DECISIONS 2026-11-18 15:45 UTC.",
           "reproduced_primary_auc": primary,
           "separation_margin": {"max_control_fraction": float(frac[y == 0].max()),
                                 "min_aml_fraction": float(frac[y == 1].min())},
           "P1_cell_count": p1_cell_count(mask, patient, ids, y),
           "P2_nested_fraction_flag": p2_nested_flag(frac, y),
           "P3_class_contribution": p3_drop_class(probs, names, patient, ids, y),
           "P4_cnmc_default_cut": p4_cnmc(a.cnmc_patients)}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
