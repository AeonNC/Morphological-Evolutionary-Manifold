"""Layer 08: synthetic-bag population study on one run's dumped embeddings.

    python scripts/run_population_study.py --run-dir RUNS/layer05/mll23_efficientnet_b0_s42 \
        --out-root RUNS/layer08 [--no-tda]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mem.topology.population_study import TDA_KEYS, analyse, fit_projection, run_bags  # noqa: E402
from mem.topology.synthetic_bags import make_bags  # noqa: E402

DESIGN = {"ks": [1, 2, 4, 8], "alphas": [0.3, 3.0], "sizes": [100, 300], "replicates": 10, "seed": 42,
          "min_pool": 100, "pca_components": 20}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--no-tda", action="store_true")
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    tr_p, va_p = run_dir / "outputs_train.npz", run_dir / "outputs_val.npz"
    tr, va = np.load(tr_p), np.load(va_p)
    names = json.loads((run_dir / "outputs_val.json").read_text())["class_order"]
    proj, evr = fit_projection(tr["embeddings"], DESIGN["pca_components"])  # fitted on TRAIN only
    z = proj(va["embeddings"])
    y, pred = va["labels"], va["logits"].argmax(1)
    bags = make_bags(y, names, ks=DESIGN["ks"], alphas=DESIGN["alphas"], sizes=DESIGN["sizes"],
                     replicates=DESIGN["replicates"], seed=DESIGN["seed"], min_pool=DESIGN["min_pool"])
    tda = None
    if not a.no_tda:
        from mem.topology.pipeline import TopologyPipeline
        pipe = TopologyPipeline()
        tda = lambda x: pipe.analyze(x, seed=0, run_stability=False)  # noqa: E731
    t0 = time.monotonic()
    rows = run_bags(bags, z, y, pred, tda=tda, seed=DESIGN["seed"])
    desc = ["pred_entropy", "dispersion"] + ([] if a.no_tda else list(TDA_KEYS))
    res = analyse(rows, desc, seed=DESIGN["seed"])
    out = Path(a.out_root) / run_dir.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bags.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"disclaimer": "Research Use Only. Synthetic bags of val cells; not patients, specimens or clones.",
            "population_unit": "synthetic bag (MLL23 has no patient/specimen/slide ids)",
            "pool": "val partition, image-level split", "projection": "StandardScaler+PCA fit on train embeddings",
            "pca_explained_variance": evr, "design": DESIGN, "tda": not a.no_tda,
            "inputs": {"outputs_train.npz": sha(tr_p), "outputs_val.npz": sha(va_p)},
            "eligible_note": "only classes with >= min_pool val cells can enter bags",
            "seconds": time.monotonic() - t0, "created_at": datetime.now(timezone.utc).isoformat(),
            "results": res}
    (out / "population_study.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: res[k] for k in ("q1_spearman_vs_true_entropy", "q2_cv_r2")}, indent=1))


if __name__ == "__main__":
    main()
