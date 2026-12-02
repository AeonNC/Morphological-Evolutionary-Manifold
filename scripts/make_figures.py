"""Publication figures from saved MEM artefacts (val-stage; no test data read).

    python scripts/make_figures.py --runs RUNS(=.../MEM/runs) --out RUNS/figures
Each figure is written as PNG (300 dpi) and PDF; every caption says Research Use Only.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUO = "Research Use Only - MLL23 val (image-level split)"


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def confusion(runs, out, run_id):
    v = json.loads((runs / "layer05" / run_id / "val_metrics.json").read_text())
    cm = np.array(v["confusion_matrix"], float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    names = v["class_order"]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), [f"{n} (n={int(cm[i].sum())})" for i, n in enumerate(names)], fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{run_id}: row-normalised confusion\n{RUO}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    save(fig, out, f"confusion_{run_id}")


def model_comparison(runs, out, ci_file):
    d = json.loads(ci_file.read_text())["models"]
    names = list(d)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for j, metric in enumerate(("balanced_accuracy", "macro_f1")):
        pts = [d[n][metric]["point"] for n in names]
        lo = [d[n][metric]["point"] - d[n][metric]["ci95"][0] for n in names]
        hi = [d[n][metric]["ci95"][1] - d[n][metric]["point"] for n in names]
        ax.errorbar(np.arange(len(names)) + (j - 0.5) * 0.2, pts, yerr=[lo, hi], fmt="o", capsize=3, label=metric)
    ax.set_xticks(range(len(names)), [n.replace("mll23_", "") for n in names], rotation=20, fontsize=8)
    ax.set_ylabel("val score (95% bootstrap CI, image-level)")
    ax.legend(fontsize=8)
    ax.set_title(RUO, fontsize=9)
    save(fig, out, "model_comparison_ci")


def reliability(runs, out, run_id):
    c = json.loads((runs / "layer07" / run_id / "calibration.json").read_text())
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for key, lab in (("calib_eval_before", "T=1"), ("calib_eval_after", f"T={c['temperature']:.2f}")):
        rel = c[key]["reliability"]
        ax.plot([b["confidence"] for b in rel], [b["accuracy"] for b in rel], "o-",
                label=f"{lab}, ECE {c[key]['ece_top_label_15bin']:.3f}")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=8)
    ax.set_title(f"{run_id}: reliability (held-out val half)\n{RUO}", fontsize=8)
    save(fig, out, f"reliability_{run_id}")


def layer08(runs, out, run_id):
    rows = list(csv.DictReader(open(runs / "layer08" / run_id / "bags.csv")))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key in zip(axes, ("pred_entropy", "h1_entropy", "total_persistence")):
        for n, m in (("100", "o"), ("300", "^")):
            sub = [r for r in rows if r["n"] == n]
            ax.scatter([float(r["true_entropy"]) for r in sub], [float(r[key]) for r in sub], s=12, marker=m,
                       label=f"bag n={n}", alpha=0.7)
        ax.set_xlabel("true composition entropy")
        ax.set_ylabel(key)
        ax.legend(fontsize=7)
    fig.suptitle(f"Layer 08 synthetic bags ({run_id}); bags are not patients - {RUO}", fontsize=9)
    save(fig, out, f"layer08_scatter_{run_id}")


ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
runs, out = Path(a.runs), Path(a.out)
for rid in ("mll23_efficientnet_b0_s42", "mll23_resnet50_s42"):
    confusion(runs, out, rid)
    reliability(runs, out, rid)
    layer08(runs, out, rid)
for f in ("bootstrap_ci_ladder.json", "bootstrap_ci.json"):
    p = runs / "layer07" / f
    if p.exists():
        model_comparison(runs, out, p)
        break
