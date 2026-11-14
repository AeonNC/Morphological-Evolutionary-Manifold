"""Governance module: claim linter, safety, gates, provenance."""
from mem.governance.claim_linter import ClaimLinter, ClaimLintResult, ClaimViolation
from mem.governance.safety import SafetyVerifier, SafetyResult
from mem.governance.gates import GateVerifier, GateResult
from mem.governance.fail_closed import FailClosedError, fail
from mem.governance.split_lock import (
    SplitLock,
    build_connected_groups,
    create_group_aware_split,
    verify_split_integrity,
)
from mem.governance.leakage import audit_protected_group_overlap, find_split_overlaps

__all__ = [
    "ClaimLinter",
    "ClaimLintResult",
    "ClaimViolation",
    "SafetyVerifier",
    "SafetyResult",
    "GateVerifier",
    "GateResult",
    "FailClosedError",
    "fail",
    "SplitLock",
    "build_connected_groups",
    "create_group_aware_split",
    "verify_split_integrity",
    "audit_protected_group_overlap",
    "find_split_overlaps",
]
