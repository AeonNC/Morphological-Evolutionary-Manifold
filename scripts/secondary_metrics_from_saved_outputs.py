#!/usr/bin/env python
"""Secondary metrics from saved model outputs (no model run, no new test access).

Research Use Only. Specified in docs/DECISIONS.md (2026-11-19 14:00 UTC) before computing; exploratory,
responding to mock peer review items R1.5 and R2.5.

A) MLL23, every seed-42 ladder run, val and locked test: balanced accuracy over classes with
   >= 30 images in that split (classes with fewer images weigh 1/18 each and swing the metric with
   one or two images), with a 2,000-resample class-stratified image bootstrap CI, plus per-class
   recall for the selected model (EfficientNet-B0).
B) C-NMC 13B (held-out fold 2): cell-level weighted F1, per-class F1 and cell-level AUROC, so the
   result can be set next to challenge papers, which usually report cell-level weighted F1 on a
   different (official test) split. Not directly comparable; labelled as such.

Inputs are the arrays saved during the single test access (outputs_test.npz) and the val dumps
(outputs_val.npz); recomputing a metric from them is not a new access to the test images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LADDER = ["resnet50", "efficientnet_b0", "vit_small", "vit_small_gla", "vit_small_gla_supcon"]


def balanced_acc_min_n(y: np.ndarray, p: np.ndarray, min_n: int = 30) -> tuple[float, list[int]]:
    classes = [c for c in np.unique(y) if (y == c).sum() >= min_n]
    return float(np.mean([(p[y == c] == c).mean() for c in classes])), [int(c) for c in classes]


def boot_ci(y, p, min_n=30, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    idx_by_c = {c: np.flatnonzero(y == c) for c in np.unique(y)}
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_c.values()])
        vals.append(balanced_acc_min_n(y[i], p[i], min_n)[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="MyDrive/MEM/runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
    R = Path(a.runs)
    res = {"disclaimer": "Research Use Only. Exploratory secondary metrics.",
           "protocol": "docs/DECISIONS.md 2026-11-19 14:00 UTC", "mll23": {}, "cnmc_13b": None}
    for c in LADDER:
        rd = R / "layer05" / f"mll23_{c}_s42"
        names = json.loads((rd / "outputs_val.json").read_text())["class_order"]
        row = {}
        for split in ("val", "test"):
            f = rd / f"outputs_{split}.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=False)
            y, p = z["labels"].astype(int), z["logits"].argmax(1)
            keep = y >= 0
            y, p = y[keep], p[keep]
            ba, cls = balanced_acc_min_n(y, p)
            row[split] = {"n": int(len(y)), "balanced_accuracy_all_classes": float(balanced_accuracy_score(y, p)),
                          "balanced_accuracy_classes_n_ge_30": ba, "ci95": boot_ci(y, p),
                          "n_classes_kept": len(cls),
                          "classes_dropped": [names[k] for k in sorted(set(np.unique(y)) - set(cls))]}
            if c == "efficientnet_b0":
                row[split]["per_class_recall"] = {names[k]: {"recall": float((p[y == k] == k).mean()),
                                                             "n": int((y == k).sum())} for k in np.unique(y)}
        res["mll23"][c] = row
    cd = R / "layer05" / "cnmc_efficientnet_b0_s42"
    if (cd / "outputs_test.npz").exists():
        z = np.load(cd / "outputs_test.npz", allow_pickle=False)
        y, L = z["labels"].astype(int), z["logits"].astype(np.float64)
        keep = y >= 0
        y, L = y[keep], L[keep]
        mapping = json.loads((cd / "label_mapping.json").read_text())["mapping"]
        inv = {v: k for k, v in mapping.items()}
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        p = P.argmax(1)
        all_idx = [k for k in range(P.shape[1]) if "all" in inv.get(k, "").lower()]
        res["cnmc_13b"] = {
            "n_cells": int(len(y)), "class_names": {str(k): inv.get(k) for k in range(P.shape[1])},
            "weighted_f1": float(f1_score(y, p, average="weighted")),
            "macro_f1": float(f1_score(y, p, average="macro")),
            "per_class_f1": {inv.get(k): float(v) for k, v in zip(range(P.shape[1]), f1_score(y, p, average=None))},
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "cell_auroc_all_vs_normal": float(roc_auc_score((y == all_idx[0]).astype(int), P[:, all_idx[0]]))
            if all_idx else None,
            "note": "held-out official training fold 2 (patient-disjoint); challenge papers report the official "
                    "test set, so the numbers are not directly comparable",
        }
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "secondary_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
