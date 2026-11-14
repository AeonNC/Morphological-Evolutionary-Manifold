"""Layer 08, EXPLORATORY POST-HOC (not pre-registered): size-normalised topology.

The pre-registered study found H0/H1/total-persistence descriptors perfectly
separated 100- from 300-cell bags. Here every bag of the same pre-registered
design is subsampled to a fixed n_fixed cells (seeded) before ALL descriptors
are computed, so bag size cannot drive them. "source_n" (the bag's original
size) is kept to check for any residual dependence.

    python scripts/run_population_study_fixed_n.py --run-dir RUNS/layer05/<run> --out-root RUNS/layer08_fixed_n
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mem.topology.population_study import TDA_KEYS, _spearman, analyse, fit_projection, run_bags  # noqa: E402
from mem.topology.synthetic_bags import make_bags  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_population_study import DESIGN  # noqa: E402

N_FIXED = 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    tr, va = np.load(run_dir / "outputs_train.npz"), np.load(run_dir / "outputs_val.npz")
    names = json.loads((run_dir / "outputs_val.json").read_text())["class_order"]
    proj, evr = fit_projection(tr["embeddings"], DESIGN["pca_components"])
    z, y, pred = proj(va["embeddings"]), va["labels"], va["logits"].argmax(1)
    bags = make_bags(y, names, ks=DESIGN["ks"], alphas=DESIGN["alphas"], sizes=DESIGN["sizes"],
                     replicates=DESIGN["replicates"], seed=DESIGN["seed"], min_pool=DESIGN["min_pool"])
    rng = np.random.default_rng(DESIGN["seed"] + 1)
    fixed = [dataclasses.replace(b, indices=rng.permutation(b.indices)[:N_FIXED],
                                 design={**b.design, "source_n": b.design["n"], "n": N_FIXED}) for b in bags]
    from mem.topology.pipeline import TopologyPipeline
    pipe = TopologyPipeline()
    t0 = time.monotonic()
    rows = run_bags(fixed, z, y, pred, tda=lambda x: pipe.analyze(x, seed=0, run_stability=False),
                    seed=DESIGN["seed"])
    desc = ["pred_entropy", "dispersion", *TDA_KEYS]
    res = analyse(rows, desc, seed=DESIGN["seed"])
    res.pop("q4_size_confound_spearman", None)  # n is constant here
    res["residual_source_n_spearman"] = {d: _spearman([r[d] for r in rows], [r["source_n"] for r in rows])
                                         for d in desc}
    out = Path(a.out_root) / run_dir.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bags_fixed_n.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "population_study_fixed_n.json").write_text(json.dumps({
        "status": "EXPLORATORY POST-HOC (not pre-registered); motivated by the size confound found in Layer 08",
        "disclaimer": "Research Use Only. Synthetic bags of val cells; not patients, specimens or clones.",
        "n_fixed": N_FIXED, "design": DESIGN, "pca_explained_variance": evr,
        "seconds": time.monotonic() - t0, "created_at": datetime.now(timezone.utc).isoformat(), "results": res},
        indent=1))
    print(json.dumps({k: res[k] for k in ("q1_spearman_vs_true_entropy", "residual_source_n_spearman")}, indent=1))
    print({k: round(v["mean"], 4) for k, v in res["q2_cv_r2"].items()})


if __name__ == "__main__":
    main()
