"""Layer 14 leakage study: patient-grouped vs cell-random 5-fold locks on C-NMC fold_0+fold_1
(pre-registered, docs/DECISIONS.md 2026-11-27).

    python scripts/build_cnmc_cv_locks.py --base-lock RUNS/layer13_cnmc/cnmc_patient_lock.json \
        --out-dir RUNS/layer14_leakage/locks

- Development pool = every member of the Layer 13B lock whose split is train or val (official fold_0+fold_1).
  The official fold_2 (Layer 13B test, already evaluated once) is put in ``excluded`` and never read.
- grouped_fK: 5 folds BY PATIENT, stratified by label (ALL/hem), seed 42. No patient in two partitions.
- leaky_fK:   5 folds BY CELL, stratified by label, seed 42; exact-duplicate groups stay together so that the
  only difference from the grouped arm is patient overlap between train and val (deliberate leakage).
- Each lock: val = fold K, train = the other 4 folds, test = empty. Summary with patient overlap is written
  next to the locks as cv_locks_summary.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

K = 5


def _fold_assign(units_by_label, seed):
    """units_by_label: {label: [unit, ...]} -> {unit: fold}, round-robin after a seeded shuffle per label."""
    rng = random.Random(seed)
    out = {}
    for lab in sorted(units_by_label):
        units = sorted(units_by_label[lab])
        rng.shuffle(units)
        for i, u in enumerate(units):
            out[u] = i % K
    return out


def build(base: dict, seed: int = 42):
    """Return {lock_name: (members, excluded, method)} and a summary. Pure function (testable)."""
    members = base["members"]
    dev = {r: m for r, m in members.items() if m["split"] in ("train", "val")}
    held = {r: m for r, m in members.items() if m["split"] == "test"}
    # exact-duplicate groups inside the dev pool (cross-partition ones were already excluded by 13B)
    group_of = {}
    for g in base.get("duplicate_groups", []):
        g_dev = sorted(r for r in g if r in dev)
        for r in g_dev:
            group_of[r] = g_dev[0]
    # grouped: unit = patient
    pat_label = {}
    for m in dev.values():
        pat_label.setdefault(m["patient_id"], m["label"])
    by_lab = defaultdict(list)
    for p, lab in pat_label.items():
        by_lab[lab].append(p)
    pfold = _fold_assign(by_lab, seed)
    # leaky: unit = duplicate group representative (usually the cell itself)
    unit_label = {}
    for r, m in dev.items():
        unit_label.setdefault(group_of.get(r, r), m["label"])
    by_lab = defaultdict(list)
    for u, lab in unit_label.items():
        by_lab[lab].append(u)
    ufold = _fold_assign(by_lab, seed)

    excluded = dict(base.get("excluded", {}))
    for r, m in held.items():
        excluded[r] = {"reason": "official fold_2 (Layer 13B locked test) held out; not used in Layer 14",
                       "member": m["member"], "file_sha256": m["file_sha256"]}
    members_of = defaultdict(list)
    for r, rep in group_of.items():
        members_of[rep].append(r)
    dup_groups = sorted(sorted(g) for g in members_of.values() if len(g) > 1)
    locks, summary = {}, {}
    for arm in ("grouped", "leaky"):
        for k in range(K):
            mem = {}
            for r, m in dev.items():
                f = pfold[m["patient_id"]] if arm == "grouped" else ufold[group_of.get(r, r)]
                mm = dict(m)
                mm["split"] = "val" if f == k else "train"
                mem[r] = mm
            tr_p = {m["patient_id"] for m in mem.values() if m["split"] == "train"}
            va_p = {m["patient_id"] for m in mem.values() if m["split"] == "val"}
            name = f"cnmc_{arm}_f{k}"
            method = {"independence_level": "patient" if arm == "grouped" else "cell (deliberately leaky)",
                      "cv": f"{K}-fold, fold {k} = val, stratified by label, seed {seed}",
                      "unit": "patient" if arm == "grouped" else "cell (exact-duplicate groups kept together)",
                      "source_lock": base.get("membership_hash"),
                      "test": "none; official fold_2 excluded",
                      "protocol": "docs/DECISIONS.md 2026-11-27 (Layer 14 leakage study)"}
            locks[name] = (mem, excluded, dup_groups, method)
            summary[name] = {
                "train_cells": sum(m["split"] == "train" for m in mem.values()),
                "val_cells": sum(m["split"] == "val" for m in mem.values()),
                "val_cells_all": sum(m["split"] == "val" and m["label"] == "all" for m in mem.values()),
                "train_patients": len(tr_p), "val_patients": len(va_p),
                "val_patients_also_in_train": len(tr_p & va_p),
            }
            if arm == "grouped" and tr_p & va_p:
                raise SystemExit(f"{name}: patients shared between train and val")
    return locks, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-lock", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from mem.detection.membership_lock import MembershipLock
    base_lock = MembershipLock.load(Path(a.base_lock))
    base_lock.verify(require_approval=True)
    base = base_lock.to_dict()
    locks, summary = build(base, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (mem, exc, dups, method) in locks.items():
        p = out / f"{name}.json"
        if p.exists():
            summary[name]["membership_hash"] = MembershipLock.load(p).membership_hash
            continue
        lock = MembershipLock(dataset_name="cnmc", archive_sha256=base["archive_sha256"], members=mem,
                              excluded=exc, duplicate_groups=dups, method=method).seal()
        lock.record_approval(approved_by="Nikhil S A (approved the Layer 14 plan in chat, 2026-11-27)",
                             approved_membership_hash=lock.membership_hash,
                             evidence="pre-registered DECISIONS 2026-11-27; folds generated by build_cnmc_cv_locks.py")
        lock.save(p)
        summary[name]["membership_hash"] = lock.membership_hash
    (out / "cv_locks_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
