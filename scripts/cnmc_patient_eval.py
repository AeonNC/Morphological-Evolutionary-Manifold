"""Layer 13B patient-level evaluation for C-NMC (pre-registered). Reads saved outputs only.

    python scripts/cnmc_patient_eval.py --run-dir RUNS/layer05/<cnmc_run> --lock LOCK.json --split test --out OUT.json

Patient score = mean calibrated P(ALL) over the patient's cells (temperature from val calibration if
given). Reports patient-level AUROC with a patient bootstrap 95 % CI, and cell-level balanced accuracy.
For --split test, the outputs must come from the single logged test evaluation (run_locked_test.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mem.app.review_assistant import softmax_t  # noqa: E402
from mem.detection.membership_lock import MembershipLock  # noqa: E402
from run_patient_level_aml import bootstrap_auc_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--lock", required=True)
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--calibration", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402

rd = Path(a.run_dir)
z = np.load(rd / f"outputs_{a.split}.npz", allow_pickle=False)
names = json.loads((rd / "label_mapping.json").read_text())["mapping"]
names = sorted(names, key=names.get)
ia = names.index("all")
T = json.loads(Path(a.calibration).read_text())["temperature"] if a.calibration else 1.0
P = softmax_t(z["logits"], float(T))[:, ia]
lock = MembershipLock.load(Path(a.lock))
pid = np.array([lock.members[str(i)]["patient_id"] for i in z["ids"]])
y_cell = (z["labels"] == ia).astype(int)
pats = sorted(set(pid))
score = np.array([P[pid == p].mean() for p in pats])
y_pat = np.array([int(y_cell[pid == p].max()) for p in pats])
res = {"split": a.split, "run_id": rd.name, "temperature": T, "n_patients": len(pats), "n_all_patients": int(y_pat.sum()),
       "n_cells": int(len(P)),
       "patient_auc": float(roc_auc_score(y_pat, score)) if 0 < y_pat.sum() < len(y_pat) else None,
       "patient_auc_ci95": bootstrap_auc_ci(y_pat, score) if 0 < y_pat.sum() < len(y_pat) else None,
       "cell_balanced_accuracy": float(balanced_accuracy_score(y_cell, (P >= 0.5).astype(int))),
       "cell_auc": float(roc_auc_score(y_cell, P)),
       "per_patient": [{"patient": p, "is_all": int(y), "mean_p_all": round(float(s), 4), "n_cells": int((pid == p).sum())}
                       for p, y, s in zip(pats, y_pat, score)],
       "note": "Research Use Only. Patient-disjoint split of C-NMC 2019 (single source); not external validation."}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "per_patient"}, indent=1))
