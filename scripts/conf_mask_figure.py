#!/usr/bin/env python
"""Conference paper figure: example cells (raw / Reinhard / Macenko) with the E2 cell mask outlined, plus a
larger random mask-QC sheet. Research Use Only. Display only: no new metric is computed.

Cells are drawn at random with a fixed seed (not chosen by appearance) from non-excluded images: 3 AML and
3 control patients, one image each, for the paper figure; 40 random images for the QC sheet."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from layer13_negative_control import EXTS  # noqa: E402
from conf_e2e3_audit import cell_mask  # noqa: E402
from stain_ablation_cache import macenko_tf, reinhard_tf  # noqa: E402


def outline(ax, m, color):
    if m is not None:
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--helmholtz-root", required=True); ap.add_argument("--flagged", required=True)
    ap.add_argument("--stain-refs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    refs = {m: json.loads((Path(a.stain_refs) / f"stain_{m}.json").read_text())["reference"] for m in ("reinhard", "macenko")}
    root = Path(a.helmholtz_root)
    data = root / "data" if (root / "data").is_dir() else next(root.rglob("data"))
    flagged = {d["file"] for d in json.loads(Path(a.flagged).read_text())}
    pats = {}
    for ent in ("control", "RUNX1_RUNX1T1"):
        for pdir in sorted(p for p in (data / ent).iterdir() if p.is_dir()):
            fs = [f for f in sorted(pdir.rglob("*")) if f.suffix.lower() in EXTS and not f.name.startswith(".")
                  and str(f.relative_to(data)) not in flagged]
            if fs:
                pats.setdefault(ent, []).append(fs)
    rng = np.random.default_rng(a.seed)
    picks = []
    for ent, lab in (("RUNX1_RUNX1T1", "AML"), ("control", "Control")):
        for k in rng.choice(len(pats[ent]), 3, replace=False):
            fs = pats[ent][k]
            picks.append((lab, fs[rng.integers(len(fs))]))
    conds = [("Raw", lambda x: (x, True)), ("Reinhard", lambda x: reinhard_tf(x, refs["reinhard"])),
             ("Macenko", lambda x: macenko_tf(x, refs["macenko"]))]
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7})
    fig, axs = plt.subplots(3, 6, figsize=(3.45, 1.95))
    log = []
    for j, (lab, f) in enumerate(picks):
        rgb = np.asarray(Image.open(f).convert("RGB"))
        for i, (cname, tf) in enumerate(conds):
            im, ok = tf(rgb)
            m = cell_mask(im)
            ax = axs[i, j]
            ax.imshow(im); outline(ax, m, "#ffd400"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if m is None:
                ax.text(72, 135, "mask failed", ha="center", fontsize=5, color="white")
            if i == 0:
                ax.set_title(lab, fontsize=6.5, pad=2)
            if j == 0:
                ax.set_ylabel(cname, fontsize=6.5)
            log.append({"file": str(f.relative_to(data)), "group": lab, "condition": cname,
                        "mask_ok": m is not None, "mask_area_frac": None if m is None else float(m.mean()), "norm_ok": bool(ok)})
    fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0.07, right=1, top=0.92, bottom=0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_example_cells_masks.png", dpi=400, facecolor="white"); plt.close(fig)
    # QC sheet: 40 random non-excluded images (raw), any patient
    allf = [(e, f) for e in pats for fs in pats[e] for f in fs]
    idx = rng.choice(len(allf), 40, replace=False)
    fig, axs = plt.subplots(5, 8, figsize=(8, 5.4))
    nfail = 0
    for ax, k in zip(axs.flat, idx):
        e, f = allf[k]
        rgb = np.asarray(Image.open(f).convert("RGB")); m = cell_mask(rgb); nfail += m is None
        ax.imshow(rgb); outline(ax, m, "#ffd400"); ax.axis("off")
        ax.set_title(("AML" if e != "control" else "Ctrl") + ("  FAIL" if m is None else ""), fontsize=6)
    fig.suptitle(f"Mask QC: 40 random raw images (seed {a.seed}); yellow = E2 cell mask; failures {nfail}/40", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "qc_mask_sheet.png", dpi=150, facecolor="white"); plt.close(fig)
    (out / "fig_example_cells_masks.json").write_text(json.dumps({"seed": a.seed, "cells": log, "qc_failures_of_40": int(nfail)}, indent=1))
    print("MASKFIG_DONE", json.dumps({"qc_failures_of_40": int(nfail)}))


if __name__ == "__main__":
    main()
