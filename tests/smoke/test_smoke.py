"""Smoke tests: CPU-only, tiny synthetic data, full pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add src to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(src_path))


class TestSmoke:
    """Smoke tests for basic functionality."""

    def test_import_mem(self):
        """Test that mem package imports."""
        import mem
        assert mem.__version__ == "0.1.0"
        assert "Research Use Only" in mem.DISCLAIMER

    def test_import_governance(self):
        """Test that governance module imports."""
        from mem.governance import ClaimLinter, SafetyVerifier, GateVerifier
        assert ClaimLinter is not None
        assert SafetyVerifier is not None
        assert GateVerifier is not None

    def test_import_security(self):
        """Test that security module imports."""
        from mem.security import SecretScanner, InputValidator, SBOMGenerator
        assert SecretScanner is not None
        assert InputValidator is not None
        assert SBOMGenerator is not None

    def test_import_privacy(self):
        """Test that privacy module imports."""
        from mem.privacy import PrivacyScanner
        assert PrivacyScanner is not None

    def test_import_utils(self):
        """Test that utils module imports."""
        from mem.utils import Config, set_seed, get_logger
        assert Config is not None
        assert set_seed is not None
        assert get_logger is not None

    def test_claim_linter_basic(self):
        """Test basic claim linter functionality."""
        from mem.governance.claim_linter import ClaimLinter
        linter = ClaimLinter()
        result = linter.lint_text("This is MRD-positive.")
        assert not result.passed

    def test_privacy_scanner_basic(self):
        """Test basic privacy scanner functionality."""
        from mem.privacy.scanner import PrivacyScanner
        scanner = PrivacyScanner()
        result = scanner.scan_text("MRN: 12345678")
        assert not result.passed

    def test_config_basic(self):
        """Test basic config functionality."""
        from mem.utils.config import Config
        config = Config()
        assert config.seed == 42

    def test_reproducibility_basic(self):
        """Test basic reproducibility functionality."""
        from mem.utils.reproducibility import set_seed, get_seed
        set_seed(42)
        assert get_seed() == 42

    def test_provenance_basic(self):
        """Test basic provenance functionality."""
        from mem.governance.provenance import RunManifest, SplitLock
        manifest = RunManifest(run_id="smoke_test")
        assert manifest.run_id == "smoke_test"
        lock = SplitLock(manifest_hash="abc")
        lock.lock()
        assert lock.verify()

    def test_cli_help(self):
        """Test that CLI help works."""
        from typer.testing import CliRunner
        from mem.cli import app
        runner = CliRunner()
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "MEM" in result.output

    def test_pipeline_smoke(self):
        """Test full pipeline smoke test with synthetic data."""
        from mem.governance.claim_linter import ClaimLinter
        from mem.privacy.scanner import PrivacyScanner
        from mem.governance.safety import SafetyVerifier
        from mem.utils.config import Config
        from mem.utils.reproducibility import set_seed

        # Set seed
        set_seed(42)

        # Create config
        config = Config(seed=42, device="cpu")

        # Run claim linter
        linter = ClaimLinter()
        result = linter.lint_text("This is a research-only framework.")
        assert result.passed

        # Run privacy scanner
        scanner = PrivacyScanner()
        result = scanner.scan_text("Clean research text.")
        assert result.passed

        # Run safety verifier
        verifier = SafetyVerifier()
        result = verifier.verify_all()
        assert isinstance(result.passed, bool)
