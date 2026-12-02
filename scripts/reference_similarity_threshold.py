"""Choose the 'unfamiliar appearance' cut-off on val: for each val cell, cosine similarity to its
nearest training-partition reference cell (same checkpoint). The cut-off is the --quantile of
val similarities (default 1 %: about 1 in 100 ordinary val cells is flagged). Also reports whether
low similarity concentrates the classifier's errors. Val only. Research Use Only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--quantile", type=float, default=0.01)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rd = Path(a.run_dir)
mt, mv = (json.loads((rd / f"outputs_{s}.json").read_text()) for s in ("train", "val"))
if mt["checkpoint_sha256"] != mv["checkpoint_sha256"]:
    raise SystemExit("train and val outputs come from different checkpoints")
zt, zv = np.load(rd / "outputs_train.npz"), np.load(rd / "outputs_val.npz")


def unit(e):
    e = e.astype(np.float32)
    return e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)


T, V = unit(zt["embeddings"]), unit(zv["embeddings"])
best = np.concatenate([(V[i:i + 512] @ T.T).max(1) for i in range(0, len(V), 512)])
err = zv["logits"].argmax(1) != zv["labels"]
thr = float(np.quantile(best, a.quantile))
low = best < thr
out = {
    "run_id": mv["run_id"], "checkpoint_sha256": mv["checkpoint_sha256"], "quantile": a.quantile,
    "min_reference_similarity": thr,
    "val_similarity_percentiles": {str(q): float(np.quantile(best, q)) for q in (0.001, 0.01, 0.05, 0.25, 0.5)},
    "error_rate_below_cutoff": float(err[low].mean()) if low.any() else None,
    "error_rate_above_cutoff": float(err[~low].mean()),
    "n_val": int(len(best)), "n_below": int(low.sum()),
    "caveat": "val cells are in-distribution; how well this flags truly new appearances (new stain/scanner) is untested.",
    "disclaimer": "Research Use Only.",
}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
