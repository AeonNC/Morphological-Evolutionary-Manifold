"""Audit summary artifact: ties manifest, duplicate, split, and labeling checks together.

This is the "audit summary" artifact required alongside the source registry,
master manifest, label mapping, duplicate candidate/adjudication log, and
split membership files/split lock. It does not perform new detection itself;
it aggregates the results of the dedicated checks (``ManifestBuilder.validate``,
``DuplicateDetector``, ``mem.governance.leakage.find_split_overlaps``,
``mem.data.validator``) into one reviewable record.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from mem.data.validator import check_label_promotion_risk, flag_missing_group_metadata
from mem.governance.leakage import find_split_overlaps
from mem.constants import PROTECTED_SPLIT_HIERARCHY


@dataclass
class AuditSummary:
    """Aggregated, evidence-backed audit result for a dataset manifest."""

    generated_at: str = ""
    record_count: int = 0
    manifest_errors: List[str] = field(default_factory=list)
    split_overlaps: Dict[str, List[str]] = field(default_factory=dict)
    duplicate_summary: Dict[str, int] = field(default_factory=dict)
    label_promotion_flags: List[Dict[str, Any]] = field(default_factory=list)
    reduced_assurance_flags: List[Dict[str, Any]] = field(default_factory=list)
    real_data_status: str = "REAL_DATA_VALIDATION_PENDING"

    def is_clean(self) -> bool:
        """True if no blocking issues (manifest errors or split overlaps) were found.

        Label-promotion and reduced-assurance flags are advisory review
        items, not blockers -- they can be legitimate, so they are reported
        but do not make the audit "unclean" on their own.
        """
        return not self.manifest_errors and not self.split_overlaps

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())


def generate_audit_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    manifest_errors: Sequence[str] = (),
    duplicate_summary: Mapping[str, int] | None = None,
    real_data_present: bool = False,
) -> AuditSummary:
    """Build an :class:`AuditSummary` from manifest records and prior check results.

    Args:
        records: Manifest records (dicts), each expected to carry a
            ``record_id`` and whatever protected/label fields are available.
        manifest_errors: Errors already found by ``ManifestBuilder.validate()``.
        duplicate_summary: Output of ``DuplicateDetector.get_summary()``, if
            duplicate detection has already been run over this manifest.
        real_data_present: Whether any record in this manifest originates
            from real (non-synthetic) data. When False, ``real_data_status``
            is set to ``REAL_DATA_VALIDATION_PENDING`` per the contract --
            synthetic-only validation is never reported as equivalent to
            real-data validation.
    """
    overlaps = find_split_overlaps(records)
    label_flags = check_label_promotion_risk(records)
    reduced_assurance = flag_missing_group_metadata(
        records, protected_fields=PROTECTED_SPLIT_HIERARCHY
    )

    return AuditSummary(
        generated_at=datetime.now(timezone.utc).isoformat(),
        record_count=len(records),
        manifest_errors=list(manifest_errors),
        split_overlaps=overlaps,
        duplicate_summary=dict(duplicate_summary or {}),
        label_promotion_flags=label_flags,
        reduced_assurance_flags=reduced_assurance,
        real_data_status=(
            "REAL_DATA_VALIDATION_PENDING" if not real_data_present else "REAL_DATA_PRESENT_UNVALIDATED"
        ),
    )
