"""Leakage and split-lock guards used from Stage 0 onward."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from mem.constants import PROTECTED_SPLIT_HIERARCHY
from mem.governance.fail_closed import fail


def find_split_overlaps(
    records: Iterable[Mapping[str, object]],
    *,
    split_field: str = "split",
) -> dict[str, list[str]]:
    """Return every protected-group identifier that appears in more than one split.

    Checks each field in ``PROTECTED_SPLIT_HIERARCHY`` independently (not just
    the highest-precedence one present on a record), so a violation on *any*
    protected column -- including a shared ``duplicate_cluster_id`` or
    ``parent_image_id`` -- is caught. This is the single detection routine
    shared by ``audit_protected_group_overlap`` (fail-closed) and
    ``mem.governance.split_lock.verify_split_integrity`` (returns violations),
    so the two call sites cannot silently diverge.
    """
    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        split = str(record.get(split_field) or "")
        if not split:
            continue
        for field in PROTECTED_SPLIT_HIERARCHY:
            value = record.get(field)
            if value in (None, "", "unknown"):
                continue
            group_to_splits[f"{field}:{value}"].add(split)
    return {key: sorted(splits) for key, splits in group_to_splits.items() if len(splits) > 1}


def audit_protected_group_overlap(
    records: Iterable[Mapping[str, object]],
    output_dir,
    *,
    split_field: str = "split",
) -> dict[str, list[str]]:
    """Fail closed if any protected group identifier appears in more than one split."""
    records = list(records)
    overlaps = find_split_overlaps(records, split_field=split_field)
    if overlaps:
        fail(
            message="PROTECTED_GROUP_OVERLAP: Protected-group identifiers appear in more than one split.",
            repair="Rebuild splits so each protected group is exclusive, then create a new SplitLock.",
            output_dir=output_dir,
            stage="G3",
            details={"overlaps": overlaps},
        )
    return overlaps
