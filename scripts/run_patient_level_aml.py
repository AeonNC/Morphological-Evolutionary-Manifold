"""Layer 13A (pre-registered, docs/DECISIONS.md 2026-11-17 19:00 UTC): AML vs control at PATIENT level
on MLL-Helmholtz, using the frozen Layer 11 classifier. Research Use Only.

    python scripts/run_patient_level_aml.py --helmholtz-root /content/mll_helmholtz \
        --config configs/app/review_assistant.yaml --out RUNS/layer13_aml

Steps: inventory (+ per-file SHA-256, partial/undecodable files excluded and logged) -> overlap
audit against MLL23 (file SHA-256, decoded-pixel SHA-256, 64-bit dHash within Hamming 4) ->
cell inference with the frozen model -> patient features -> patient-level metrics. No model is
trained on MLL-Helmholtz except the secondary composition logistic regression, which is fitted
inside patient-level CV folds only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SUSPICIOUS = ("myeloblast", "promyelocyte_atypical", "hairy_cell", "lymphocyte_neoplastic")
EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def dhash64(im) -> int:
    from PIL import Image
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def file_and_pixel_hash(p: Path):
    from PIL import Image
    b = p.read_bytes()
    im = Image.open(p)
    im.load()
    rgb = im.convert("RGB")
    return hashlib.sha256(b).hexdigest(), hashlib.sha256(rgb.tobytes()).hexdigest(), dhash64(rgb), rgb


def near_dup_pairs(a: np.ndarray, b: np.ndarray, max_ham: int = 4):
    """Pairs (i, j) with Hamming(a_i, b_j) <= max_ham, via 4 x 16-bit band LSH (exact for max_ham <= 3,
    and catches most at 4)."""
    cand = set()
    for band in range(4):
        sh = 16 * band
        idx = defaultdict(list)
        for j, h in enumerate(b):
            idx[(int(h) >> sh) & 0xFFFF].append(j)
        for i, h in enumerate(a):
            for j in idx.get((int(h) >> sh) & 0xFFFF, ()):
                cand.add((i, j))
    return [(i, j) for i, j in cand if bin(int(a[i]) ^ int(b[j])).count("1") <= max_ham]


def bootstrap_auc_ci(y, s, n_boot=2000, seed=42):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--helmholtz-root", required=True, help="folder that contains data/<entity>/<patient>/")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--entities", nargs="+", default=["control", "RUNX1_RUNX1T1"])
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from mem.app.review_app import build_pipeline, load_config
    from mem.detection.membership_lock import MembershipLock
    cfg = load_config(a.config)
    data = Path(a.helmholtz_root) / "data"
    if not data.is_dir():
        hits = list(Path(a.helmholtz_root).rglob("data"))
        data = next((h for h in hits if any((h / e).is_dir() for e in a.entities)), data)
    log = {"started": datetime.now(timezone.utc).isoformat(), "data_root": str(data), "entities": a.entities,
           "excluded_files": [], "protocol": "docs/DECISIONS.md 2026-11-17 19:00 UTC"}

    # 1. inventory + hashes
    recs = []
    for ent in a.entities:
        ed = data / ent
        if not ed.is_dir():
            raise SystemExit(f"missing entity folder {ed}")
        for pdir in sorted(x for x in ed.iterdir() if x.is_dir()):
            for f in sorted(pdir.iterdir()):
                if f.suffix.lower() not in EXTS or f.name.startswith("."):
                    if f.is_file():
                        log["excluded_files"].append({"file": str(f.relative_to(data)), "reason": "not an image / partial"})
                    continue
                try:
                    fh, ph, dh, _ = file_and_pixel_hash(f)
                except Exception as e:  # noqa: BLE001 - logged, file excluded
                    log["excluded_files"].append({"file": str(f.relative_to(data)), "reason": f"decode error: {e}"})
                    continue
                recs.append({"path": f, "entity": ent, "patient": f"{ent}/{pdir.name}", "sha": fh, "pix": ph, "dh": dh})
    pats = sorted({r["patient"] for r in recs})
    log["n_images"], log["n_patients"] = len(recs), len(pats)
    log["patients_per_entity"] = {e: len({r["patient"] for r in recs if r["entity"] == e}) for e in a.entities}
    print("inventory:", log["patients_per_entity"], "images", len(recs), "excluded", len(log["excluded_files"]))

    # 2. overlap audit vs MLL23
    lock = MembershipLock.load(Path(cfg["lock_path"]))
    m_sha = {m["file_sha256"] for m in lock.members.values()}
    exact = [r for r in recs if r["sha"] in m_sha]
    mroot = Path(cfg["data_root"])
    from PIL import Image
    m_pix, m_dh = set(), []
    for m in lock.members.values():
        p = mroot / m["member"].split("::", 1)[-1]
        im = Image.open(p).convert("RGB")
        m_pix.add(hashlib.sha256(im.tobytes()).hexdigest())
        m_dh.append(dhash64(im))
    pix = [r for r in recs if r["pix"] in m_pix]
    near = near_dup_pairs(np.array([r["dh"] for r in recs], dtype=np.uint64), np.array(m_dh, dtype=np.uint64))
    near_idx = sorted({i for i, _ in near})
    overlap = {"exact_file": len(exact), "decoded_pixel": len(pix), "dhash_hamming_le4": len(near_idx),
               "n_helmholtz_images": len(recs), "n_mll23_images": len(m_dh)}
    log["overlap_audit_vs_mll23"] = overlap
    print("overlap audit:", overlap)
    flagged = {id(r) for r in exact} | {id(r) for r in pix} | {id(recs[i]) for i in near_idx}
    if flagged:
        (out / "overlap_flagged.json").write_text(json.dumps(
            [{"file": str(r["path"].relative_to(data)), "patient": r["patient"]} for r in recs if id(r) in flagged], indent=1))
    recs = [r for r in recs if id(r) not in flagged]
    log["n_images_after_overlap_exclusion"] = len(recs)

    # 3. inference with the frozen Layer 11 model
    pipe = build_pipeline(cfg)
    names = pipe.names
    cache = out / "cell_probs.npz"
    if cache.exists():
        zc = np.load(cache, allow_pickle=False)
        if list(zc["source_file"]) == [str(r["path"].relative_to(data)) for r in recs]:
            print("reusing saved cell probabilities", cache)
            P = zc["probs"].astype(np.float64)
            recs_probs_done = True
        else:
            raise SystemExit("saved cell_probs.npz does not match the current file list; move it away to recompute")
    else:
        recs_probs_done = False
    probs = []
    for i in (range(0, len(recs), a.batch) if not recs_probs_done else []):
        ims = [Image.open(r["path"]).convert("RGB") for r in recs[i:i + a.batch]]
        probs.append(pipe.classify(ims))
        if (i // a.batch) % 20 == 0:
            print(f"  inference {i + len(ims)}/{len(recs)}", flush=True)
    if not recs_probs_done:
        P = np.concatenate(probs)
        np.savez_compressed(out / "cell_probs.npz", probs=P.astype(np.float32),
                            patient=np.array([r["patient"] for r in recs]), entity=np.array([r["entity"] for r in recs]),
                            source_file=np.array([str(r["path"].relative_to(data)) for r in recs]))

    # 4. patient features + metrics
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sidx = [names.index(s) for s in SUSPICIOUS]
    top, conf = P.argmax(1), P.max(1)
    rows = []
    for p in sorted({r["patient"] for r in recs}):
        m = np.array([r["patient"] == p for r in recs])
        susp_cells = np.isin(top[m], sidx) & (conf[m] >= 0.5)
        rows.append({"patient": p, "y": int(not p.startswith("control/")), "n_cells": int(m.sum()),
                     "flag": int(susp_cells.any()), "susp_fraction": float(susp_cells.mean()),
                     "blast_fraction": float(((top[m] == names.index("myeloblast")) & (conf[m] >= 0.5)).mean()),
                     "composition": P[m].mean(0).tolist()})
    y = np.array([r["y"] for r in rows])
    sf = np.array([r["susp_fraction"] for r in rows])
    bf = np.array([r["blast_fraction"] for r in rows])
    fl = np.array([r["flag"] for r in rows])
    X = np.array([r["composition"] for r in rows])
    res = {
        "n_patients": int(len(y)), "n_aml": int(y.sum()), "n_control": int((1 - y).sum()),
        "primary_auc_suspicious_fraction": float(roc_auc_score(y, sf)),
        "primary_auc_ci95_patient_bootstrap": bootstrap_auc_ci(y, sf),
        "auc_blast_fraction": float(roc_auc_score(y, bf)), "auc_blast_fraction_ci95": bootstrap_auc_ci(y, bf),
        "rule_flag": {"sensitivity": float(fl[y == 1].mean()), "specificity": float(1 - fl[y == 0].mean()),
                      "flagged_aml": int(fl[y == 1].sum()), "flagged_control": int(fl[y == 0].sum())},
    }
    cv = []
    oof_all = []
    for seed in range(5):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        cv.append(float(roc_auc_score(y, oof)))
        oof_all.append(oof)
    res["secondary_composition_logreg_cv_auc"] = {"per_seed": cv, "mean": float(np.mean(cv)), "sd": float(np.std(cv)),
                                                  "ci95_patient_bootstrap_seed0": bootstrap_auc_ci(y, oof_all[0])}
    clf_all = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)
    coef = clf_all[-1].coef_[0]
    res["composition_logreg_coefficients_all_patients"] = sorted(
        [{"class": n, "coef": float(c)} for n, c in zip(names, coef)], key=lambda d: -abs(d["coef"]))[:8]
    res["per_patient"] = [{k: v for k, v in r.items() if k != "composition"} for r in rows]
    log["results"] = res
    log["finished"] = datetime.now(timezone.utc).isoformat()
    log["limitations"] = ["one AML subtype (RUNX1::RUNX1T1) vs controls; other subtypes untested",
                          "classifier trained on MLL23 from the same laboratory: not external validation",
                          "patient-level entity labels; cell-level truth unknown"]
    (out / "layer13_aml_patient_level.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_patient",)}, indent=1))


if __name__ == "__main__":
    main()
