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


@dataclass
class SplitLock:
    """Immutable split assignment record."""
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
        """Load split lock from file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)


def create_group_aware_split(
    records: List[Dict],
    split_ratios: Dict[str, float] = None,
    seed: int = 42,
) -> Dict[str, str]:
    """Create group-aware split assignments.

    All records sharing a protected group belong to exactly one split.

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

    random.seed(seed)

    # Group records by protected identifiers
    group_to_records: Dict[str, List[str]] = {}
    record_to_group: Dict[str, str] = {}

    for record in records:
        record_id = record.get("record_id", "")
        # Find the highest-precedence protected group
        group_key = None
        for field in PROTECTED_SPLIT_HIERARCHY:
            value = record.get(field)
            if value not in (None, "", "unknown"):
                group_key = f"{field}:{value}"
                break

        if group_key:
            if group_key not in group_to_records:
                group_to_records[group_key] = []
            group_to_records[group_key].append(record_id)
            record_to_group[record_id] = group_key

    # Assign splits to groups
    group_to_split: Dict[str, str] = {}
    groups = list(group_to_records.keys())
    random.shuffle(groups)

    # Calculate split boundaries
    split_names = list(split_ratios.keys())
    split_boundaries = []
    cumulative = 0.0
    for split_name in split_names:
        cumulative += split_ratios[split_name]
        split_boundaries.append((split_name, cumulative))

    # Assign groups to splits
    for i, group in enumerate(groups):
        fraction = (i + 0.5) / len(groups)
        for split_name, boundary in split_boundaries:
            if fraction <= boundary:
                group_to_split[group] = split_name
                break

    # Assign splits to records
    record_to_split: Dict[str, str] = {}
    for record in records:
        record_id = record.get("record_id", "")
        group_key = record_to_group.get(record_id)
        if group_key:
            record_to_split[record_id] = group_to_split.get(group_key, "train")
        else:
            # No protected group, assign randomly
            record_to_split[record_id] = random.choice(split_names)

    return record_to_split


def verify_split_integrity(
    records: List[Dict],
    split_assignments: Dict[str, str],
) -> List[str]:
    """Verify that no protected group crosses splits.

    Returns:
        List of violations. Empty list means valid.
    """
    violations = []

    # Group records by protected identifiers
    group_to_splits: Dict[str, set] = {}

    for record in records:
        record_id = record.get("record_id", "")
        split = split_assignments.get(record_id, "")

        for field in PROTECTED_SPLIT_HIERARCHY:
            value = record.get(field)
            if value not in (None, "", "unknown"):
                group_key = f"{field}:{value}"
                if group_key not in group_to_splits:
                    group_to_splits[group_key] = set()
                group_to_splits[group_key].add(split)

    # Check for violations
    for group_key, splits in group_to_splits.items():
        if len(splits) > 1:
            violations.append(
                f"Protected group {group_key} appears in multiple splits: {sorted(splits)}"
            )

    return violations
