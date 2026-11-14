"""Manifest-level membership and labeling validation.

Two concerns the contract calls out specifically for the dataset layer:

1. "A caller-provided split string is insufficient" -- any code that fits a
   statistic, selects a threshold, or otherwise consumes "the train split"
   must validate the actual record IDs it was given against a locked split's
   real membership, not just trust a ``split="train"`` field on the record.
   ``validate_membership`` is that check. (``mem.preprocessing.fit_guard``
   already enforces the equivalent policy for preprocessing fit operations;
   this module provides the same guarantee for any other manifest consumer,
   e.g. dataset-layer statistics or threshold selection, without requiring
   every caller to depend on the preprocessing module.)
2. A patient's disease/diagnosis label must not be silently promoted to every
   cell image extracted from that patient -- a cell's malignant/benign status
   is not implied by its patient's diagnosis. ``check_label_promotion_risk``
   flags (does not block) records where this looks like it may have happened.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence

REDUCED_ASSURANCE = "REDUCED_ASSURANCE_NO_GROUP_METADATA"


class MembershipError(ValueError):
    """Raised when claimed split membership cannot be validated against a lock."""


def validate_membership(
    record_ids: Sequence[str],
    *,
    locked_member_ids: Iterable[str],
    claimed_split: str = "train",
) -> None:
    """Validate that every given record ID is a genuine, locked member of the claimed split.

    Args:
        record_ids: Record IDs the caller intends to fit/calibrate/select on.
        locked_member_ids: The real membership of ``claimed_split`` as
            recorded in a locked SplitLock/manifest -- never derived from
            the caller's own ``split=`` string.
        claimed_split: Name of the split being validated against, used only
            for the error message.

    Raises:
        MembershipError: If any record ID is not a verified member of the
            locked split, or if no record IDs were given at all (an empty
            fit is not evidence of being "on the train split").
    """
    if not record_ids:
        raise MembershipError(
            f"No record IDs supplied; cannot verify membership in split "
            f"'{claimed_split}'."
        )
    locked = set(locked_member_ids)
    unknown = [rid for rid in record_ids if rid not in locked]
    if unknown:
        raise MembershipError(
            f"{len(unknown)} record ID(s) are not verified members of the "
            f"locked '{claimed_split}' split (first few: {unknown[:5]}). "
            f"A record's own split= field is not sufficient evidence of "
            f"membership; it must appear in the locked split's membership."
        )


def validate_unknown_record_id(record_id: str, known_record_ids: Iterable[str]) -> None:
    """Raise if ``record_id`` does not exist in the manifest at all.

    Distinct from ``validate_membership``: this rejects IDs that were never
    part of any dataset record, as opposed to IDs that exist but belong to
    the wrong split.
    """
    if record_id not in set(known_record_ids):
        raise MembershipError(f"Unknown record_id: {record_id!r} is not present in the manifest.")


def check_label_promotion_risk(records: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    """Flag cell-level records whose disease/diagnosis label looks patient-promoted.

    A cell crop inheriting its patient's overall diagnosis (e.g. every cell
    from an AML patient being labeled "malignant") rather than carrying its
    own annotated cell-level label is exactly the risk the contract names:
    "A cell from a leukemia patient is not automatically a malignant cell."

    This cannot prove mislabeling from the manifest alone -- it flags
    records for review rather than rejecting them, since a genuinely
    cell-annotated record can legitimately carry the same label value as
    its patient's diagnosis.

    A record is flagged when it:
      - represents a cropped cell (``is_cropped_cell`` truthy), AND
      - carries a disease/leukemia-category label, AND
      - has no ``annotation_confidence`` recorded, i.e. there is no evidence
        the label came from a per-cell annotation rather than being copied
        from patient-level metadata.

    Returns:
        List of ``{"record_id": ..., "reason": ...}`` entries for records
        that should be reviewed before being trusted as genuine cell-level
        labels.
    """
    flagged: List[Dict[str, object]] = []
    for record in records:
        if not record.get("is_cropped_cell"):
            continue
        has_disease_label = bool(record.get("disease_label") or record.get("leukemia_category"))
        if not has_disease_label:
            continue
        if record.get("annotation_confidence"):
            continue
        flagged.append({
            "record_id": record.get("record_id", ""),
            "reason": (
                "Cropped cell carries a disease/leukemia_category label with no "
                "annotation_confidence recorded -- cannot distinguish a genuine "
                "per-cell annotation from a label copied from patient-level "
                "diagnosis. Review before using this label for cell-level "
                "supervision."
            ),
        })
    return flagged


def flag_missing_group_metadata(
    records: Sequence[Mapping[str, object]],
    *,
    protected_fields: Sequence[str],
) -> List[Dict[str, object]]:
    """Return reduced-assurance entries for records with no protected-group identifier.

    A record with none of ``protected_fields`` populated cannot be checked
    for leakage against any other record -- it is treated as its own
    singleton group by split construction, which is only safe if it truly
    has no relationship to any other record. Since that cannot be verified
    from the manifest alone, such records get an explicit reduced-assurance
    status rather than a silent assumption of independence.
    """
    flagged: List[Dict[str, object]] = []
    for record in records:
        has_any_group_field = any(
            record.get(field) not in (None, "", "unknown") for field in protected_fields
        )
        if not has_any_group_field:
            flagged.append({
                "record_id": record.get("record_id", ""),
                "status": REDUCED_ASSURANCE,
                "reason": (
                    "No protected-group identifier present; leakage-freeness "
                    "relative to other records cannot be verified and is not "
                    "assumed."
                ),
            })
    return flagged
