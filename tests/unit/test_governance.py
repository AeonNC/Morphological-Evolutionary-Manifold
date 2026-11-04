"""Unit tests for governance module."""
from __future__ import annotations

from mem.governance.fail_closed import FailClosedError, fail
from mem.governance.claim_linter import ClaimLinter
from mem.governance.safety import SafetyVerifier
from mem.governance.gates import GateVerifier


class TestFailClosed:
    """Test fail-closed error handling."""

    def test_fail_closed_error_creation(self):
        """Test creating a FailClosedError."""
        error = FailClosedError(
            message="Test failure",
            stage="test_stage",
            details={"key": "value"},
            repair_hint="Fix the test",
        )
        assert error.message == "Test failure"
        assert error.stage == "test_stage"
        assert error.details == {"key": "value"}
        assert error.repair_hint == "Fix the test"

    def test_fail_closed_error_to_json(self):
        """Test FailClosedError JSON serialization."""
        error = FailClosedError(message="Test failure", stage="test_stage")
        json_str = error.to_json()
        assert "Test failure" in json_str
        assert "test_stage" in json_str

    def test_fail_closed_error_save_artifact(self, tmp_path):
        """Test saving failure artifact."""
        error = FailClosedError(message="Test failure", stage="test_stage")
        artifact_path = error.save_failure_artifact(tmp_path)
        assert artifact_path.exists()
        content = artifact_path.read_text()
        assert "Test failure" in content


class TestGovernanceIntegration:
    """Test governance module integration."""

    def test_claim_linter_import(self):
        """Test that claim linter can be imported."""
        linter = ClaimLinter()
        assert linter is not None

    def test_safety_verifier_import(self):
        """Test that safety verifier can be imported."""
        verifier = SafetyVerifier()
        assert verifier is not None

    def test_gate_verifier_import(self):
        """Test that gate verifier can be imported."""
        verifier = GateVerifier()
        assert verifier is not None
