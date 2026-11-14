"""Tests for gate promotion integrity (GateVerifier).

Covers the Stage 1 contract's required "invalid gate promotion" test
category and its acceptance criterion: "Governance status cannot be
changed to approved merely by constructing a JSON field."
"""
from __future__ import annotations

import json

from mem.governance.gates import GateVerifier


def _write_gate(path, gate_id: str, payload: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{gate_id.lower()}_gate.json").write_text(json.dumps(payload))


class TestGatePromotion:
    def test_bare_status_pass_is_rejected_without_human_approval(self, tmp_path):
        """The exact attack this category exists for: write
        {"status": "PASS"} with no reviewer record and expect it to
        promote the gate. It must not."""
        _write_gate(tmp_path, "G0", {"schema_version": 1, "status": "PASS"})
        verifier = GateVerifier(gates_dir=tmp_path)
        assert verifier.verify_gate("G0") is False
        assert any("human_approval" in f for f in verifier.result.failures)

    def test_ai_named_approver_is_rejected(self, tmp_path):
        """A human_approval block naming an AI/automated actor as the
        approver must not count as a human decision."""
        _write_gate(
            tmp_path, "G0",
            {
                "schema_version": 1,
                "status": "PASS",
                "human_approval": {"approved_by": "Claude", "approved_at": "2026-01-01T00:00:00Z"},
            },
        )
        verifier = GateVerifier(gates_dir=tmp_path)
        assert verifier.verify_gate("G0") is False

    def test_empty_approver_is_rejected(self, tmp_path):
        _write_gate(
            tmp_path, "G0",
            {
                "schema_version": 1,
                "status": "PASS",
                "human_approval": {"approved_by": "   ", "approved_at": "2026-01-01T00:00:00Z"},
            },
        )
        verifier = GateVerifier(gates_dir=tmp_path)
        assert verifier.verify_gate("G0") is False

    def test_valid_human_approval_promotes_gate(self, tmp_path):
        """A genuine recorded reviewer decision is sufficient."""
        _write_gate(
            tmp_path, "G0",
            {
                "schema_version": 1,
                "status": "PASS",
                "human_approval": {
                    "approved_by": "Dr. T. Poongodi",
                    "approved_at": "2026-01-01T00:00:00Z",
                    "approval_reference": "review-notes-2026-01-01",
                },
            },
        )
        verifier = GateVerifier(gates_dir=tmp_path)
        assert verifier.verify_gate("G0") is True
        assert "G0" in verifier.result.gates_passed

    def test_unknown_schema_version_is_rejected(self, tmp_path):
        _write_gate(
            tmp_path, "G0",
            {
                "schema_version": 999,
                "status": "PASS",
                "human_approval": {"approved_by": "Reviewer", "approved_at": "2026-01-01"},
            },
        )
        verifier = GateVerifier(gates_dir=tmp_path)
        assert verifier.verify_gate("G0") is False

    def test_missing_gate_file_fails_closed(self, tmp_path):
        verifier = GateVerifier(gates_dir=tmp_path)
        assert verifier.verify_gate("G0") is False
