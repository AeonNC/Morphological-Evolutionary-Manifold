"""Build the TXL-PBC detector membership lock (sealed, unapproved).

Inputs are measured artifacts, never hand-typed membership:
  * image_hashes.jsonl + .meta.json from scripts/hash_archive_images.py
  * ncc_pairs.json from scripts/ncc_pairs.py
  * configs/data/txl_pbc_duplicate_adjudication.json (rule + visual verdicts)

Usage:
  python scripts/build_txl_pbc_lock.py HASHES.jsonl NCC.json ADJUDICATION.json OUT_LOCK.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mem.detection.membership_lock import MembershipLock  # noqa: E402

PRIORITY = {"train": 0, "val": 1, "test": 2}


def _key(member: str) -> str:
    """'TXL-PBC_Dataset/TXL-PBC/images/train/<stem>.png' -> 'train/<stem>'"""
    split, name = member.split("/")[-2:]
    return f"{split}/{name.rsplit('.', 1)[0]}"


def _hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def build(hashes_path: Path, ncc_path: Path, adj_path: Path) -> MembershipLock:
    recs = [json.loads(l) for l in hashes_path.read_text().splitlines() if l.strip()]
    meta = json.loads(hashes_path.with_suffix(".meta.json").read_text())
    if any("error" in r for r in recs):
        raise SystemExit("hash file contains decode errors; refusing to lock")
    adj = json.loads(adj_path.read_text())
    rule = adj["rule"]
    by_key = {_key(r["member"]): r for r in recs}

    # candidate edges
    edges = {}
    keys = sorted(by_key)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if _hamming(by_key[a]["dhash64"], by_key[b]["dhash64"]) <= rule["group_if_dhash_hamming_le"]:
                edges[(a, b)] = "dhash"
    for s, a, b in json.loads(ncc_path.read_text())["pairs"]:
        a, b = sorted((a.rsplit(".", 1)[0], b.rsplit(".", 1)[0]))
        if s >= rule["group_if_ncc_ge"]:
            edges.setdefault((a, b), "ncc")
    verdict = {tuple(sorted((v["a"], v["b"]))): v["verdict"] for v in adj["visual_verdicts"]}
    for pair, v in verdict.items():
        if v == "duplicate":
            edges[pair] = "visual"
        elif v == "not_duplicate":
            edges.pop(pair, None)

    # connected components
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    comps = {}
    for k in keys:
        comps.setdefault(find(k), []).append(k)
    groups = [sorted(g) for g in comps.values() if len(g) > 1]

    rid = lambda k: f"txl_pbc:{k.split('/')[1]}"  # noqa: E731
    members, excluded = {}, {}
    for k, r in by_key.items():
        members[rid(k)] = {"split": k.split("/")[0], "file_sha256": r["file_sha256"], "member": r["member"]}
    for g in groups:
        splits = {k.split("/")[0] for k in g}
        if len(splits) == 1:
            continue
        keep = min(splits, key=PRIORITY.get)
        for k in g:
            if k.split("/")[0] != keep:
                m = members.pop(rid(k))
                excluded[rid(k)] = {
                    "reason": f"near-duplicate of a {keep} record (official split {m['split']})",
                    "official_split": m["split"], "file_sha256": m["file_sha256"], "member": m["member"],
                    "group": json.dumps([rid(x) for x in g]),
                }
    lock = MembershipLock(
        dataset_name="txl_pbc",
        archive_sha256=meta["archive_sha256"],
        members=members,
        excluded=excluded,
        duplicate_groups=[[rid(k) for k in g] for g in groups],
        method={
            "hash_script_sha256": meta["script_sha256"],
            "hash_file_sha256": meta["out_sha256"],
            "adjudication": adj_path.name,
            "rule": rule,
            "edges_by_source": {s: sum(1 for v in edges.values() if v == s) for s in ("dhash", "ncc", "visual")},
            "cross_split_policy": adj["cross_split_policy"],
            "independence_level": "image (no patient/slide ids in release)",
        },
    )
    return lock.seal()


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    if len(argv) != 4:
        print(__doc__)
        return 2
    lock = build(Path(argv[0]), Path(argv[1]), Path(argv[2]))
    lock.save(Path(argv[3]))
    print(json.dumps({"counts": lock.counts(), "duplicate_groups": len(lock.duplicate_groups),
                      "membership_hash": lock.membership_hash}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
