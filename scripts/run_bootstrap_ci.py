"""Bootstrap CIs (image-level, class-stratified) for finished runs + paired differences.

    python scripts/run_bootstrap_ci.py --runs-root RUNS/layer05 --out RUNS/layer07/bootstrap_ci.json \
        --run mll23_resnet50_s42 --run mll23_efficientnet_b0_s42 --pair mll23_efficientnet_b0_s42:mll23_resnet50_s42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mem.evaluation.bootstrap import bootstrap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    y_ref, ids_ref, preds, k = None, None, {}, None
    for r in a.run:
        d = np.load(Path(a.runs_root) / r / "outputs_val.npz")
        ids = [str(x) for x in d["ids"]]
        if ids_ref is None:
            y_ref, ids_ref, k = d["labels"], ids, d["logits"].shape[1]
        elif ids != ids_ref or not np.array_equal(d["labels"], y_ref):
            raise RuntimeError(f"{r}: val ids/labels differ from {a.run[0]}; paired bootstrap impossible")
        preds[r] = d["logits"].argmax(1)
    pairs = [tuple(p.split(":")) for p in a.pair]
    res = bootstrap(y_ref, preds, k, n_boot=a.n_boot, seed=42, pairs=pairs)
    res["note"] = ("Research Use Only. Image-level resampling (MLL23 has no patient ids): intervals ignore "
                   "patient/slide clustering and are optimistic relative to patient-level CIs.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for m, v in res["models"].items():
        print(m, {n: (round(x["point"], 4), [round(c, 4) for c in x["ci95"]]) for n, x in v.items()})
    for p, v in res["paired_differences"].items():
        print(p, {n: (round(x["point"], 4), [round(c, 4) for c in x["ci95"]], x["fraction_draws_le_0"])
                  for n, x in v.items()})


if __name__ == "__main__":
    main()
