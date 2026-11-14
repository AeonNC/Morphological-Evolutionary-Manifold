"""Build a membership lock for a folder-labelled single-cell dataset
(e.g. MLL23: one zip per class, ``<class>/<image>``), from measured artifacts.

Inputs:
  * one or more ``image_hashes.jsonl`` from scripts/hash_archive_images.py
    (one per class zip; each with its ``.meta.json``);
  * near-duplicate candidates from scripts/near_duplicates_gpu.py;
  * a rule file: {"group_if_ncc_ge": x, "group_if_dhash_le": k,
    "visual_verdicts": [...], "fractions": {"train":.7,"val":.15,"test":.15}, "seed": 42}.

Grouping: duplicate candidates meeting the rule are unioned; each connected
group is assigned to one partition. Groups whose members carry different
class labels are excluded entirely (conflicting labels). Assignment is
stratified by class (groups are labelled by their class) with a fixed seed.
Independence is image-level only unless patient/slide ids are available.

Usage:
  python scripts/build_folder_label_lock.py DATASET RULE.json NEAR.json OUT_LOCK.json HASHES.jsonl [...]
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.detection.membership_lock import MembershipLock  # noqa: E402


def _label_of(member: str) -> str:
    """'<zip>::<class>/<file>' or '<class>/<file>' -> class (first folder)."""
    path = member.split("::", 1)[-1]
    return path.split("/")[0]


def build(dataset: str, rule: dict, near: dict, hash_files) -> MembershipLock:
    recs, metas = {}, []
    for hf in hash_files:
        hf = Path(hf)
        meta = json.loads(hf.with_suffix(".meta.json").read_text())
        metas.append(meta)
        for line in hf.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                raise SystemExit(f"decode error in {hf}: {r}")
            key = f"{meta['archive']}::{r['member']}"
            recs[key] = r
    keys = sorted(recs)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    verdict = {tuple(sorted((v["a"], v["b"]))): v["verdict"] for v in rule.get("visual_verdicts", [])}
    n_edges = 0
    for p in near["pairs"]:
        a, b = p["a"], p["b"]
        if a not in parent or b not in parent:
            raise SystemExit(f"near-duplicate pair refers to unknown image: {a} / {b}")
        v = verdict.get(tuple(sorted((a, b))))
        hit = p.get("ncc", -1) >= rule["group_if_ncc_ge"] or p.get("dhash", 99) <= rule["group_if_dhash_le"]
        if v == "not_duplicate":
            continue
        if hit or v == "duplicate":
            parent[find(a)] = find(b)
            n_edges += 1
    groups = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)

    rid = lambda k: f"{dataset}:{_label_of(k)}/{k.rsplit('/', 1)[-1].rsplit('.', 1)[0]}"  # noqa: E731
    excluded, by_class = {}, defaultdict(list)
    dup_groups = []
    for g in groups.values():
        g = sorted(g)
        labels = {_label_of(k) for k in g}
        if len(g) > 1:
            dup_groups.append([rid(k) for k in g])
        if len(labels) > 1:
            for k in g:
                excluded[rid(k)] = {"reason": "near-duplicate group with conflicting class labels",
                                    "labels": json.dumps(sorted(labels)), "file_sha256": recs[k]["file_sha256"],
                                    "member": k}
            continue
        by_class[labels.pop()].append(g)

    rng = random.Random(rule["seed"])
    fr = rule["fractions"]
    members = {}
    for cls in sorted(by_class):
        gl = sorted(by_class[cls])
        rng.shuffle(gl)
        n = sum(len(g) for g in gl)
        targets = {"train": fr["train"] * n, "val": fr["val"] * n}
        filled = {"train": 0, "val": 0, "test": 0}
        for g in gl:  # fill val and test first so tiny classes still get evaluation members
            if filled["val"] < targets["val"] - 1e-9 or (filled["val"] == 0 and n >= 3):
                part = "val"
            elif filled["test"] < (n - targets["train"] - targets["val"]) - 1e-9 or (filled["test"] == 0 and n >= 3):
                part = "test"
            else:
                part = "train"
            filled[part] += len(g)
            for k in g:
                members[rid(k)] = {"split": part, "file_sha256": recs[k]["file_sha256"], "member": k,
                                   "label": cls}
    if len(members) + len(excluded) != len(keys) or len(set(members) | set(excluded)) != len(keys):
        raise SystemExit("record-id collision or loss while building the lock")
    lock = MembershipLock(
        dataset_name=dataset,
        archive_sha256=json.dumps(sorted((m["archive"], m["archive_sha256"]) for m in metas)),
        members=members, excluded=excluded, duplicate_groups=dup_groups,
        method={"adjudication": "rule file", "rule": {k: v for k, v in rule.items() if k != "visual_verdicts"},
                "n_visual_verdicts": len(rule.get("visual_verdicts", [])), "n_union_edges": n_edges,
                "hash_files": [m["out_sha256"] for m in metas],
                "independence_level": "image (no patient ids in release)",
                "label_source": "class folder name (original label, unmapped)"},
    )
    return lock.seal()


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if len(a) < 5:
        print(__doc__)
        return 2
    dataset, rule, near, out, *hashes = a
    lock = build(dataset, json.loads(Path(rule).read_text()), json.loads(Path(near).read_text()), hashes)
    lock.save(Path(out))
    per = defaultdict(lambda: defaultdict(int))
    for m in lock.members.values():
        per[m["label"]][m["split"]] += 1
    print(json.dumps({"counts": lock.counts(), "duplicate_groups": len(lock.duplicate_groups),
                      "membership_hash": lock.membership_hash,
                      "per_class": {k: dict(v) for k, v in sorted(per.items())}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
