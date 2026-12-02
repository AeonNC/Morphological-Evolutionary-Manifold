"""Layer 13B: patient-level membership lock for C-NMC 2019 (pre-registered, docs/DECISIONS.md 2026-11-17 19:00 UTC).

    python scripts/build_cnmc_patient_lock.py --cnmc-root /content/cnmc --out RUNS/layer13_cnmc/cnmc_patient_lock.json

- Official fold_2 -> test (held out, evaluated once). fold_0 + fold_1 -> train/val, split BY PATIENT
  (about 20 % of patients to val, stratified by ALL/normal, seed 42).
- Exact duplicates (decoded-pixel SHA-256) are grouped; a duplicate group that would span
  partitions is excluded entirely and logged.
- Each member keeps its patient id, so the lock proves no patient is in two partitions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnmc-root", required=True, help="folder containing C-NMC_training_data/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from PIL import Image

    from mem.data.adapters import CNMCAdapter
    from mem.detection.membership_lock import MembershipLock
    root = Path(a.cnmc_root)
    if not (root / "C-NMC_training_data").is_dir():
        hit = next((p.parent for p in root.rglob("C-NMC_training_data") if p.is_dir()), None)
        if hit is None:
            raise SystemExit(f"C-NMC_training_data not found under {root}")
        root = hit
    ad = CNMCAdapter(root)
    errs = ad.validate()
    if errs:
        raise SystemExit(f"adapter validation failed: {errs}")
    recs = ad.load_records()
    print("records", len(recs), "rejected", len(getattr(ad, "rejected", [])))
    for r in recs:
        p = Path(r["image_path"])
        r["_p"] = p
        r["_sha"] = hashlib.sha256(p.read_bytes()).hexdigest()
        r["_pix"] = hashlib.sha256(Image.open(p).convert("RGB").tobytes()).hexdigest()
        r["_fold"] = json.loads(r["notes"])["official_split"]
    # patient -> label, fold
    pat = {}
    for r in recs:
        pid, lab, fold = r["patient_id"], r["blast_label"], r["_fold"]
        prev = pat.setdefault(pid, (lab, fold))
        if prev[1] != fold:
            raise SystemExit(f"patient {pid} appears in two official folds")
    rng = random.Random(a.seed)
    split_of = {}
    for lab in ("all", "hem"):
        dev = sorted(p for p, (l, f) in pat.items() if f != "fold_2" and l == lab)
        rng.shuffle(dev)
        n_val = max(1, round(a.val_fraction * len(dev)))
        for i, p in enumerate(dev):
            split_of[p] = "val" if i < n_val else "train"
    for p, (l, f) in pat.items():
        if f == "fold_2":
            split_of[p] = "test"
    groups = defaultdict(list)
    for r in recs:
        groups[r["_pix"]].append(r)
    members, excluded, dup_groups = {}, {}, []
    for g in groups.values():
        parts = {split_of[r["patient_id"]] for r in g}
        rid = lambda r: f"cnmc:{r['blast_label']}/{r['_p'].stem}"  # noqa: E731
        if len(g) > 1:
            dup_groups.append(sorted(rid(r) for r in g))
        for r in g:
            rel = str(r["_p"].relative_to(root))
            if len(parts) > 1:
                excluded[rid(r)] = {"reason": "exact duplicate group spans partitions", "member": rel,
                                    "file_sha256": r["_sha"]}
                continue
            members[rid(r)] = {"split": split_of[r["patient_id"]], "file_sha256": r["_sha"], "member": rel,
                               "label": r["blast_label"], "patient_id": r["patient_id"]}
    lock = MembershipLock(
        dataset_name="cnmc", archive_sha256="local folder (C-NMC_training_data); see source registry",
        members=members, excluded=excluded, duplicate_groups=dup_groups,
        method={"independence_level": "patient", "test": "official fold_2 (held out)",
                "val": f"{a.val_fraction} of fold_0+fold_1 patients, stratified by label, seed {a.seed}",
                "duplicates": "decoded-pixel SHA-256 groups; cross-partition groups excluded",
                "protocol": "docs/DECISIONS.md 2026-11-17 19:00 UTC"}).seal()
    lock.record_approval(approved_by="AI assistant under standing delegation from Nikhil S A (human review pending)",
                         approved_membership_hash=lock.membership_hash,
                         evidence="pre-registered protocol; patient-disjointness asserted by build_cnmc_patient_lock.py")
    # verify patient disjointness
    by_split = defaultdict(set)
    for m in members.values():
        by_split[m["split"]].add(m["patient_id"])
    for s1 in by_split:
        for s2 in by_split:
            if s1 < s2 and by_split[s1] & by_split[s2]:
                raise SystemExit(f"patients shared between {s1} and {s2}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    lock.save(Path(a.out))  # refuses to overwrite an existing lock
    summary = {s: {"patients": len(by_split[s]),
                   "patients_all": len({m["patient_id"] for m in members.values() if m["split"] == s and m["label"] == "all"}),
                   "cells": sum(m["split"] == s for m in members.values())} for s in ("train", "val", "test")}
    print(json.dumps({"summary": summary, "excluded": len(excluded), "duplicate_groups": len(dup_groups),
                      "data_root": str(root), "hash": lock.membership_hash}, indent=1))


if __name__ == "__main__":
    main()
