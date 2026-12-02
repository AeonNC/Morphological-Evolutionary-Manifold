"""One line per run: val bal-acc, CV R2 (B1+B2 vs +topology) raw and fixed-n, per-fold gains."""
import json
import sys
from pathlib import Path

runs = Path(sys.argv[1])
for p in sorted((runs / "layer08").glob("*/population_study.json")):
    r = p.parent.name
    q = json.loads(p.read_text())["results"]["q2_cv_r2"]
    bacc = json.loads((runs / "layer05" / r / "val_metrics.json").read_text())["balanced_accuracy"]
    gain = [round(b - a, 4) for a, b in zip(q["B1+B2_dispersion"]["folds"], q["B1+B2+T_topology"]["folds"])]
    f = runs / "layer08_fixed_n" / r / "population_study_fixed_n.json"
    fx = ""
    if f.exists():
        qf = json.loads(f.read_text())["results"]["q2_cv_r2"]
        fx = f"fixed-n gain {qf['B1+B2+T_topology']['mean'] - qf['B1+B2_dispersion']['mean']:+.4f}"
    print(f"{r:34s} val_bacc {bacc:.3f} | B1 {q['B1_pred_entropy']['mean']:.4f} B1+B2 {q['B1+B2_dispersion']['mean']:.4f} "
          f"+T {q['B1+B2+T_topology']['mean']:.4f} gain {q['B1+B2+T_topology']['mean'] - q['B1+B2_dispersion']['mean']:+.4f} "
          f"folds {gain} | {fx}")
