"""Qualitative error review (val only): image grids of the most frequent confusions.

    python scripts/error_montage.py --run-dir RUNS/layer05/<run> --cache /content/mll23_cache \
        --lock LOCK.json --out RUNS/figures [--pairs 4 --per 8]
Images come from the val uint8 cache (same pixels the model saw). Research Use Only.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--lock", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pairs", type=int, default=4)
ap.add_argument("--per", type=int, default=8)
a = ap.parse_args()
run = Path(a.run_dir)
d = np.load(run / "outputs_val.npz")
cfg = json.loads((run / "run_manifest.json").read_text())
mh = cfg["data"]["membership_hash"]
size = cfg["config"]["image_size"]
cache_p = Path(a.cache) / f"{mh[:12]}_val_{size}.npy"
idx = json.loads(cache_p.with_suffix(".index.json").read_text())
ids = [str(x) for x in d["ids"]]
if idx["ids"] != ids:
    raise SystemExit("cache order differs from dumped outputs; refusing to pair images with predictions")
arr = np.load(cache_p, mmap_mode="r")
names = json.loads((run / "outputs_val.json").read_text())["class_order"]
y, logit = d["labels"], d["logits"]
p = logit.argmax(1)
prob = np.exp(logit - logit.max(1, keepdims=True))
prob /= prob.sum(1, keepdims=True)
pairs = {}
for t, q in zip(y, p):
    if t != q:
        pairs[(t, q)] = pairs.get((t, q), 0) + 1
top = sorted(pairs.items(), key=lambda kv: -kv[1])[: a.pairs]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(len(top), a.per, figsize=(a.per * 1.3, len(top) * 1.55))
for r, ((t, q), n) in enumerate(top):
    sel = np.flatnonzero((y == t) & (p == q))
    sel = rng.choice(sel, size=min(a.per, sel.size), replace=False)
    for c in range(a.per):
        ax = axes[r, c]
        ax.axis("off")
        if c < sel.size:
            img = np.asarray(arr[sel[c]])
            ax.imshow(img.transpose(1, 2, 0) if img.shape[0] == 3 else img)
            ax.set_title(f"p={prob[sel[c], q]:.2f}", fontsize=6)
    axes[r, 0].text(-0.1, 0.5, f"true {names[t]}\n-> pred {names[q]}\n(n={n})", transform=axes[r, 0].transAxes,
                    ha="right", va="center", fontsize=7)
fig.suptitle(f"{run.name}: most frequent val confusions (random examples) - Research Use Only", fontsize=8)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"errors_{run.name}.{ext}", dpi=200, bbox_inches="tight")
print("top confusions:", [(names[t], names[q], n) for (t, q), n in top])
