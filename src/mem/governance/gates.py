"""Gate Verifier: quality gate enforcement.

A later gate may never bypass an earlier failed gate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from mem.governance.schema_versioning import (
    UnknownSchemaVersionError,
    check_schema_version,
)

GATE_SCHEMA_VERSION = 1
GATE_SUPPORTED_SCHEMA_VERSIONS = (1,)


@dataclass
class GateResult:
    """Result of gate verification."""
    passed: bool = True
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    gates_passed: List[str] = field(default_factory=list)
    gates_failed: List[str] = field(default_factory=list)

    def add_failure(self, gate: str, message: str) -> None:
        self.failures.append(f"[{gate}] {message}")
        self.gates_failed.append(gate)
        self.passed = False

    def add_pass(self, gate: str) -> None:
        self.gates_passed.append(gate)


# ─── Gate Definitions ────────────────────────────────────────────────────────

GATE_DEFINITIONS = {
    "G0": {
        "name": "Environment/Dependency Integrity",
        "description": "All dependencies pinned, no vulnerabilities, no secrets",
        "checks": ["dependencies_installed", "no_secrets", "sbom_generated"],
    },
    "G1": {
        "name": "Dataset Source/License/Provenance/Schema",
        "description": "All datasets have approved SOURCE_METADATA",
        "checks": ["source_metadata_valid", "license_known", "schema_valid"],
    },
    "G2": {
        "name": "Privacy and Input Security",
        "description": "No PHI in data, all inputs validated",
        "checks": ["privacy_scan_passed", "input_validation_passed"],
    },
    "G3": {
        "name": "Duplicate/Near-Duplicate/Split Leakage",
        "description": "No protected-group overlap across splits",
        "checks": ["duplicate_audit_passed", "split_lock_valid", "no_leakage"],
    },
    "G4": {
        "name": "Preprocessing and Image QC",
        "description": "All images pass QC, no preprocessing leakage",
        "checks": ["image_qc_passed", "stain_validation_passed"],
    },
    "G5": {
        "name": "Training Safety/Reproducibility",
        "description": "Deterministic training, checkpoint hashes verified",
        "checks": ["deterministic_mode", "checkpoint_hash_valid", "reproducibility_verified"],
    },
    "G6": {
        "name": "Performance/Calibration/Robustness/Abstention",
        "description": "Calibration passes, robustness suite passes",
        "checks": ["calibration_passed", "robustness_passed", "ood_tests_passed"],
    },
    "G7": {
        "name": "Topology Stability and Claim Scope",
        "description": "TDA stable, no prohibited claims",
        "checks": ["topology_stable", "claim_linter_passed"],
    },
    "G8": {
        "name": "Rare-Cell Mixture/Threshold/Scope",
        "description": "Mixtures valid, threshold locked, scope correct",
        "checks": ["mixture_audit_passed", "threshold_locked", "scope_claim_valid"],
    },
    "G9": {
        "name": "Report/Citation/Claim/Provenance",
        "description": "Reports have provenance, citations valid, claims valid",
        "checks": ["report_provenance_valid", "citations_valid", "claim_linter_passed"],
    },
    "G10": {
        "name": "Final Release Checklist",
        "description": "All gates passed, documentation complete",
        "checks": ["all_gates_passed", "documentation_complete"],
    },
}


class GateVerifier:
    """Verifies quality gates.

    A later gate may never bypass an earlier failed gate.
    """

    def __init__(self, gates_dir: Optional[Path] = None) -> None:
        self.gates_dir = gates_dir or Path("outputs/audits")
        self.result = GateResult()

    def verify_all_gates(self) -> GateResult:
        """Verify all gates in order."""
        for gate_id in sorted(GATE_DEFINITIONS.keys()):
            self.verify_gate(gate_id)
        return self.result

    def verify_gate(self, gate_id: str) -> bool:
        """Verify a single gate."""
        if gate_id not in GATE_DEFINITIONS:
            self.result.add_failure(gate_id, f"Unknown gate: {gate_id}")
            return False

        gate = GATE_DEFINITIONS[gate_id]
        gate_file = self.gates_dir / f"{gate_id.lower()}_gate.json"

        if not gate_file.exists():
            self.result.add_failure(gate_id, f"Gate file not found: {gate_file}")
            return False

        try:
            data = json.loads(gate_file.read_text())
        except Exception as e:
            self.result.add_failure(gate_id, f"Could not parse gate file: {e}")
            return False

        try:
            check_schema_version(
                data,
                schema_name=f"Gate[{gate_id}]",
                supported_versions=GATE_SUPPORTED_SCHEMA_VERSIONS,
            )
        except UnknownSchemaVersionError as e:
            self.result.add_failure(gate_id, str(e))
            return False

        status = data.get("status")
        if status not in ("PASS", "PASS_WITH_LIMITATIONS"):
            self.result.add_failure(gate_id, f"Gate status: {status or 'UNKNOWN'}")
            return False

        # A gate cannot be promoted to PASS merely by an AI-generated
        # (or hand-written) JSON field claiming "status": "PASS". A
        # real, recorded human/reviewer decision is required: who
        # approved it, when, and a reference to the evidence they
        # reviewed. This is deliberately checked here, in the one
        # place every gate promotion goes through, rather than trusted
        # per-caller.
        approval_error = self._validate_human_approval(gate_id, data)
        if approval_error:
            self.result.add_failure(gate_id, approval_error)
            return False

        if status == "PASS":
            self.result.add_pass(gate_id)
            print(f"[PASS] {gate_id}: {gate['name']}")
        else:
            self.result.add_pass(gate_id)
            self.result.warnings.append(f"[{gate_id}] Passed with limitations")
            print(f"[PASS WITH LIMITATIONS] {gate_id}: {gate['name']}")
        return True

    @staticmethod
    def _validate_human_approval(gate_id: str, data: Dict) -> Optional[str]:
        """Return an error string if ``data["human_approval"]`` is not a
        genuine recorded reviewer decision, else None.

        Required fields: ``approved_by`` (non-empty reviewer identity,
        not a generic/AI value) and ``approved_at`` (a timestamp). Both
        must be present -- an empty/placeholder value does not count.
        """
        approval = data.get("human_approval")
        if not isinstance(approval, dict):
            return (
                f"Gate claims status={data.get('status')} but has no "
                "human_approval record (approved_by + approved_at). An "
                "AI-generated or hand-edited status field alone cannot "
                "promote a gate."
            )
        approved_by = approval.get("approved_by")
        approved_at = approval.get("approved_at")
        if not isinstance(approved_by, str) or not approved_by.strip():
            return "Gate's human_approval.approved_by is missing or empty."
        if approved_by.strip().lower() in {"ai", "claude", "assistant", "model", "auto", "automated"}:
            return (
                f"Gate's human_approval.approved_by ({approved_by!r}) names an "
                "AI/automated actor, not a human reviewer; this is not a valid "
                "human approval."
            )
        if not isinstance(approved_at, str) or not approved_at.strip():
            return "Gate's human_approval.approved_at is missing or empty."
        return None

    def verify_gate_order(self) -> bool:
        """Verify that no later gate passes while an earlier gate fails."""
        gate_order = sorted(GATE_DEFINITIONS.keys())
        first_failure = None

        for gate_id in gate_order:
            if gate_id in self.result.gates_failed:
                first_failure = gate_id
                break

        if first_failure is None:
            return True

        # Check that no later gate passed
        first_fail_idx = gate_order.index(first_failure)
        for gate_id in gate_order[first_fail_idx + 1:]:
            if gate_id in self.result.gates_passed:
                self.result.add_failure(
                    gate_id,
                    f"Gate {gate_id} passed but earlier gate {first_failure} failed"
                )
                return False

        return True

    def get_release_status(self) -> str:
        """Get final release status."""
        if not self.result.passed:
            return "BLOCKED"
        if self.result.warnings:
            return "PASS_WITH_DOCUMENTED_LIMITATIONS"
        return "PASS"

    def to_json(self) -> str:
        """Convert result to JSON."""
        return json.dumps({
            "passed": self.result.passed,
            "release_status": self.get_release_status(),
            "gates_passed": self.result.gates_passed,
            "gates_failed": self.result.gates_failed,
            "failures": self.result.failures,
            "warnings": self.result.warnings,
        }, indent=2)
