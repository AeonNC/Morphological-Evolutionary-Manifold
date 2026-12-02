"""Layer 09: simulated rare-cell screening benchmark on MLL23 embeddings (val only).

    python scripts/run_rare_cell_benchmark.py --lock LOCK.json --out-root RUNS/layer09 \
        --features probe=RUNS/layer05/mll23_probe_resnet50_imagenet \
        --features effb0=RUNS/layer05/mll23_efficientnet_b0_s42

Research Use Only. Simulated MRD-style rare-cell screening, not clinical MRD.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mem.anomaly.baselines import (DistanceToCenterDetector, IsolationForestBaseline,  # noqa: E402
                                   KNNDistanceDetector, MahalanobisDetector)
from mem.anomaly.rare_cell_benchmark import (apply_threshold, cell_level_metrics, screening_table,  # noqa: E402
                                             tpr_at_fpr, bag_alert_probability)
from mem.detection.membership_lock import MembershipLock  # noqa: E402
from mem.evaluation.calibration_protocol import split_for_calibration  # noqa: E402

REFERENCE = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil"]
TARGETS = ["myeloblast", "promyelocyte_atypical", "hairy_cell"]
DESIGN = {"pca_components": 50, "fprs": [0.01, 0.001], "screen_n_cells": 10000,
          "prevalences": [1e-4, 1e-3, 1e-2], "max_bag_false_alert": 0.05, "split_salt": "rare-v1", "seed": 42}


def load_features(path: Path, split: str):
    if (path / f"outputs_{split}.npz").exists():
        d = np.load(path / f"outputs_{split}.npz")
        excl = json.loads((path / "run_manifest.json").read_text())["config"].get("exclude_labels", [])
        if set(TARGETS) <= set(excl):
            kind = f"supervised classifier embedding trained WITHOUT target classes {sorted(excl)}"
        else:
            kind = "supervised classifier embedding (trained WITH target labels)"
        return d["embeddings"], [str(x) for x in d["ids"]], kind
    idx = json.loads((path / f"emb_{split}.index.json").read_text())
    return np.load(path / f"emb_{split}.npy"), idx["ids"], f"frozen {idx['extractor']} ({idx['weights']}), label-free"


SVDD = {"hidden_dim": 128, "epochs": 150, "batch_size": 256, "lr": 1e-4, "weight_decay": 1e-6, "center_eps": 0.1}


class DeepSVDDAdapter:
    """Deep SVDD (mem.anomaly.models) behind the same fit/score interface as the baselines."""

    def __init__(self, input_dim: int):
        from mem.anomaly.models import AnomalyDetector
        self.det = AnomalyDetector(input_dim=input_dim, hidden_dim=SVDD["hidden_dim"], seed=DESIGN["seed"],
                                   lr=SVDD["lr"], weight_decay=SVDD["weight_decay"], center_eps=SVDD["center_eps"])

    def fit(self, X, record_ids=None, train_record_ids=None):
        self.det.fit(X, record_ids=record_ids, train_record_ids=train_record_ids, epochs=SVDD["epochs"],
                     batch_size=SVDD["batch_size"], seed=DESIGN["seed"])
        if self.det.collapse_report.collapsed:
            raise RuntimeError(f"Deep SVDD collapsed: {self.det.collapse_report}")
        return self

    def score(self, X):
        return self.det.predict(X)


def detectors(input_dim: int):
    return {"distance_to_center": DistanceToCenterDetector(), "mahalanobis": MahalanobisDetector(),
            "knn5": KNNDistanceDetector(k=5),
            "isolation_forest": IsolationForestBaseline(random_state=DESIGN["seed"]),
            "deep_svdd": DeepSVDDAdapter(input_dim)}


def min_flagged_for(fpr: float, n: int, cap: float) -> int:
    m = 1
    while bag_alert_probability(n, 0.0, 0.0, fpr, m) > cap:
        m += 1
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--features", action="append", required=True, help="name=run_dir")
    a = ap.parse_args()
    lock = MembershipLock.load(Path(a.lock))
    lock.verify(require_approval=True)
    label = {rid: m["label"] for rid, m in lock.members.items()}
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    results = {}
    for spec in a.features:
        name, path = spec.split("=", 1)
        Xtr, ids_tr, kind = load_features(Path(path), "train")
        Xva, ids_va, _ = load_features(Path(path), "val")
        if ids_tr != lock.ids("train") or ids_va != lock.ids("val"):
            raise RuntimeError(f"{name}: embedding rows do not match lock membership")
        ytr = np.array([label[r] for r in ids_tr])
        yva = np.array([label[r] for r in ids_va])
        ref_tr = np.isin(ytr, REFERENCE)
        sc = StandardScaler().fit(Xtr[ref_tr])
        pca = PCA(DESIGN["pca_components"], random_state=0).fit(sc.transform(Xtr[ref_tr]))
        proj = lambda x: pca.transform(sc.transform(x))  # noqa: E731
        Ztr = proj(Xtr[ref_tr])
        ref_tr_ids = [r for r, k in zip(ids_tr, ref_tr) if k]
        fitted = {}
        for dn, det in detectors(Ztr.shape[1]).items():
            fitted[dn] = det.fit(Ztr, record_ids=ref_tr_ids, train_record_ids=lock.ids("train"))
        svdd = fitted["deep_svdd"].det
        results[name] = {"deep_svdd": {"config": SVDD, "first_last_epoch_loss": [svdd.epoch_losses[0], svdd.epoch_losses[-1]],
                                       "collapse_report": vars(svdd.collapse_report)},
                         "features": kind, "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
                         "n_train_reference": int(ref_tr.sum()), "targets": {}}
        for tgt in TARGETS:
            keep = np.isin(yva, REFERENCE + [tgt])
            ids_k = [r for r, k in zip(ids_va, keep) if k]
            is_t = (yva[keep] == tgt)
            thr_i, ev_i = split_for_calibration(ids_k, is_t.astype(int), salt=DESIGN["split_salt"])
            Z = proj(Xva[keep])
            per = {}
            for dn, det in fitted.items():
                s = det.score(Z)
                row = {"assessment_cell_metrics": cell_level_metrics(s[ev_i], is_t[ev_i]), "operating_points": {}}
                for f in DESIGN["fprs"]:
                    sel = tpr_at_fpr(s[thr_i], is_t[thr_i], f)
                    ass = apply_threshold(s[ev_i], is_t[ev_i], sel["threshold"])
                    m = min_flagged_for(max(sel["achieved_fpr"], 1e-9), DESIGN["screen_n_cells"],
                                        DESIGN["max_bag_false_alert"])
                    row["operating_points"][f"fpr_{f:g}"] = {
                        "selected_on_threshold_half": sel, "assessment_half": ass,
                        "bag_rule_min_flagged": m,
                        "screening_model": screening_table(ass["tpr"], ass["fpr"], n_cells=DESIGN["screen_n_cells"],
                                                           prevalences=DESIGN["prevalences"], min_flagged=m)}
                per[dn] = row
            results[name]["targets"][tgt] = {"n_threshold_half": len(thr_i), "n_assessment_half": len(ev_i),
                                             "n_target_val": int(is_t.sum()), "detectors": per}
            best = max(per, key=lambda d: per[d]["assessment_cell_metrics"]["auroc"])
            print(name, tgt, "best AUROC", best, round(per[best]["assessment_cell_metrics"]["auroc"], 4),
                  "AUPRC", round(per[best]["assessment_cell_metrics"]["auprc"], 4), flush=True)
    out = Path(a.out_root)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"disclaimer": "Research Use Only. Simulated rare-cell screening on MLL23 val cells; not clinical MRD; "
                          "'target' is a cell-type label, not a malignancy call.",
            "reference_types": REFERENCE, "target_types": TARGETS, "design": DESIGN,
            "membership_hash": lock.membership_hash, "independence_level": "image (no patient ids)",
            "bag_model": "independent-cell binomial model; real specimens violate independence",
            "created_at": datetime.now(timezone.utc).isoformat(), "results": results}
    p = out / "rare_cell_benchmark.json"
    p.write_text(json.dumps(meta, indent=1))
    print("wrote", p, hashlib.sha256(p.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
