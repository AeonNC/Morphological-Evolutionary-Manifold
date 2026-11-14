"""Training-gate enforcement for the detector subsystem.

The contract requires that detector training only ever proceed against an
approved source registry, a valid manifest, completed duplicate review, and
a locked split -- and that the detector's own native loader/augmentations
cannot bypass approved data membership by, e.g., being handed a raw directory
of images instead of a membership-checked record list.

This module does not run any training itself; it is the gate a caller
(e.g. a future `detection.backend.UltralyticsYOLODetector.train()` orchestration
script) must pass before training is allowed to start. All checks here use
`mem.data.validator.validate_membership`, the same "a split string alone is
not proof of membership" guard the dataset layer uses -- a training script
cannot bypass it by trusting the records' own `split=` field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Mapping, Sequence

from mem.data.validator import MembershipError, validate_membership


class TrainingGateError(ValueError):
    """Raised when a detector training run's prerequisites are not met."""


@dataclass
class TrainingGateResult:
    """Machine-readable record of whether a training run was authorized to start."""
    passed: bool
    reasons: List[str] = field(default_factory=list)


def require_training_gate(
    train_record_ids: Sequence[str],
    *,
    locked_train_member_ids: Iterable[str],
    source_registry_approved: bool,
    duplicate_review_completed: bool,
    split_lock_present: bool,
) -> TrainingGateResult:
    """Verify all prerequisites before a detector training run may start.

    Raises:
        TrainingGateError: If any prerequisite fails. The exception message
            lists every failing prerequisite, not just the first.
    """
    reasons: List[str] = []

    if not source_registry_approved:
        reasons.append("Source registry is not marked approved.")
    if not duplicate_review_completed:
        reasons.append("Duplicate-candidate review has not been completed.")
    if not split_lock_present:
        reasons.append("No split lock is present; splits are not locked.")

    try:
        validate_membership(
            train_record_ids,
            locked_member_ids=locked_train_member_ids,
            claimed_split="train",
        )
    except MembershipError as e:
        reasons.append(str(e))

    if reasons:
        raise TrainingGateError(
            "Detector training gate failed:\n- " + "\n- ".join(reasons)
        )

    return TrainingGateResult(passed=True, reasons=[])
