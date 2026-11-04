"""Unit tests for safety verifier."""
from __future__ import annotations

from mem.governance.safety import SafetyVerifier


class TestSafetyVerifier:
    """Test safety verifier functionality."""

    def setup_method(self):
        self.verifier = SafetyVerifier()

    def test_verify_all_returns_result(self):
        """Test that verify_all returns a result."""
        result = self.verifier.verify_all()
        assert hasattr(result, "passed")
        assert hasattr(result, "failures")
        assert hasattr(result, "warnings")

    def test_python_version_check(self):
        """Test Python version check."""
        self.verifier.check_python_version()
        # Should pass on Python 3.10+
        assert self.verifier.result.passed or len(self.verifier.result.failures) == 0

    def test_dependencies_check(self):
        """Test dependencies check."""
        self.verifier.check_dependencies()
        # May fail if dependencies not installed, but should not raise
        assert isinstance(self.verifier.result.passed, bool)

    def test_output_directory_check(self):
        """Test output directory check."""
        self.verifier.check_output_directory()
        assert self.verifier.result.passed

    def test_fail_closed_mode_check(self):
        """Test fail-closed mode check."""
        self.verifier.check_fail_closed_mode()
        assert self.verifier.result.passed

    def test_to_json(self):
        """Test JSON serialization."""
        self.verifier.verify_all()
        json_str = self.verifier.to_json()
        assert '"passed"' in json_str
        assert '"failures"' in json_str
