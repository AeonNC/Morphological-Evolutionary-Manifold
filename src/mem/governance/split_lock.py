"""SplitLock: immutable split assignment record.

Once locked, a split cannot be changed without a new SplitLock.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from mem.constants import PROTECTED_SPLIT_HIERARCHY
from mem.governance.schema_versioning import check_schema_version

SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)


@dataclass
class SplitLock:
    """Immutable split assignment record."""
    schema_version: int = SCHEMA_VERSION
    manifest_hash: str = ""
    split_hash: str = ""
    dataset_fingerprints: Dict[str, str] = field(default_factory=dict)
    seed: int = 42
    group_identifiers: Dict[str, List[str]] = field(default_factory=dict)
    timestamp: str = ""
    lock_status: str = "UNLOCKED"
    change_request_reference: str = ""

    def lock(self) -> None:
        """Lock the split."""
        self.timestamp = datetime.utcnow().isoformat()
        self.lock_status = "LOCKED"
        self.split_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Compute split hash."""
        data = json.dumps({
            "manifest_hash": self.manifest_hash,
            "dataset_fingerprints": self.dataset_fingerprints,
            "seed": self.seed,
            "group_identifiers": self.group_identifiers,
            "timestamp": self.timestamp,
        }, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()

    def verify(self) -> bool:
        """Verify split lock integrity."""
        if self.lock_status != "LOCKED":
            return False
        return self.split_hash == self._compute_hash()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Path) -> None:
        """Save split lock to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())

    @classmethod
    def load(cls, path: Path) -> "SplitLock":
        """Load split lock from file.

        Raises UnknownSchemaVersionError if the on-disk record has no
        schema_version, a non-integer one, or one this code does not
        know how to read.
        """
        with open(path) as f:
            data = json.load(f)
        check_schema_version(
            data,
            schema_name="SplitLock",
            supported_versions=SUPPORTED_SCHEMA_VERSIONS,
        )
        return cls(**data)


class _UnionFind:
    """Minimal union-find (disjoint-set) helper for connected-component grouping."""

    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        self._parent.setdefault(x, x)
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # path compression
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[ra] = rb


def build_connected_groups(records: List[Dict]) -> Dict[str, str]:
    """Group records into connected components over ALL protected relationships.

    A record's protected-group membership is not just its highest-precedence
    identifier: every field in ``PROTECTED_SPLIT_HIERARCHY`` that is present
    (patient/subject/specimen/slide, parent image, confirmed duplicate
    cluster, near-duplicate cluster, etc.) contributes an edge. Two records
    sharing *any* of these field values end up in the same connected
    component, and transitively, so do any records connected through a
    third record (A shares patient with B; B is a confirmed duplicate of C
    => A, B, C are one component). This replaces the previous
    single-highest-precedence-field grouping, which silently ignored every
    other protected column and could place transitively linked records in
    different splits.

    Returns:
        Mapping from record_id to a stable connected-component ID.
    """
    uf = _UnionFind()
    record_ids: List[str] = []

    for record in records:
        record_id = record.get("record_id", "")
        record_ids.append(record_id)
        uf.find(record_id)  # ensure every record has its own node, even if ungrouped
        for field_name in PROTECTED_SPLIT_HIERARCHY:
            value = record.get(field_name)
            if value in (None, "", "unknown"):
                continue
            value_node = f"__value__:{field_name}:{value}"
            uf.union(record_id, value_node)

    # Canonicalize component IDs to the lexicographically smallest record_id
    # in the component, so the same input always produces the same group ID.
    root_to_members: Dict[str, List[str]] = {}
    for record_id in record_ids:
        root = uf.find(record_id)
        root_to_members.setdefault(root, []).append(record_id)

    record_to_group: Dict[str, str] = {}
    for members in root_to_members.values():
        group_id = f"group:{min(members)}"
        for record_id in members:
            record_to_group[record_id] = group_id

    return record_to_group


def create_group_aware_split(
    records: List[Dict],
    split_ratios: Dict[str, float] = None,
    seed: int = 42,
) -> Dict[str, str]:
    """Create group-aware split assignments.

    All records in the same connected component (see
    ``build_connected_groups``) belong to exactly one split. Unlike the
    single-highest-precedence-field grouping this replaces, a record that is
    linked to others through *any* protected field (not just the first one
    present) is kept with its whole component.

    Args:
        records: List of record dictionaries.
        split_ratios: Dictionary mapping split names to ratios (e.g., {"train": 0.7, "val": 0.15, "test": 0.15}).
        seed: Random seed.

    Returns:
        Dictionary mapping record IDs to split names.
    """
    import random

    if split_ratios is None:
        split_ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

    rng = random.Random(seed)

    record_to_group = build_connected_groups(records)

    group_to_records: Dict[str, List[str]] = {}
    for record_id, group_key in record_to_group.items():
        group_to_records.setdefault(group_key, []).append(record_id)

    # Assign splits to groups (every record belongs to exactly one group,
    # including singleton groups for records with no protected identifiers).
    groups = sorted(group_to_records.keys())
    rng.shuffle(groups)

    split_names = list(split_ratios.keys())
    split_boundaries = []
    cumulative = 0.0
    for split_name in split_names:
        cumulative += split_ratios[split_name]
        split_boundaries.append((split_name, cumulative))

    group_to_split: Dict[str, str] = {}
    for i, group in enumerate(groups):
        fraction = (i + 0.5) / len(groups)
        for split_name, boundary in split_boundaries:
            if fraction <= boundary:
                group_to_split[group] = split_name
                break
        else:
            group_to_split[group] = split_names[-1]

    record_to_split: Dict[str, str] = {
        record_id: group_to_split[group_key]
        for record_id, group_key in record_to_group.items()
    }
    return record_to_split


def verify_split_integrity(
    records: List[Dict],
    split_assignments: Dict[str, str],
) -> List[str]:
    """Verify that no protected group (connected component) crosses splits.

    Delegates to :func:`mem.governance.leakage.find_split_overlaps`, the
    same detection logic ``audit_protected_group_overlap`` uses, so the
    two entry points cannot silently diverge.

    Returns:
        List of violations. Empty list means valid.
    """
    from mem.governance.leakage import find_split_overlaps

    merged_records = [
        {**record, "split": split_assignments.get(record.get("record_id", ""), "")}
        for record in records
    ]
    overlaps = find_split_overlaps(merged_records)
    return [
        f"Protected group {key} appears in multiple splits: {splits}"
        for key, splits in overlaps.items()
    ]
