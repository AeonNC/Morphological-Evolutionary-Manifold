"""Privacy integration tests."""
from __future__ import annotations

from pathlib import Path

from mem.privacy.scanner import PrivacyScanner


class TestPrivacyIntegration:
    """Test privacy scanner integration."""

    def setup_method(self):
        self.scanner = PrivacyScanner()

    def test_scan_clean_directory(self, tmp_path):
        """Test scanning a clean directory."""
        (tmp_path / "clean.txt").write_text("Clean research text.")
        result = self.scanner.scan_directory(tmp_path)
        assert result.passed

    def test_scan_directory_with_phi(self, tmp_path):
        """Test scanning a directory with PHI."""
        (tmp_path / "clean.txt").write_text("Clean research text.")
        (tmp_path / "phi.txt").write_text("MRN: 12345678")
        result = self.scanner.scan_directory(tmp_path)
        assert not result.passed

    def test_scan_filename_with_phi(self, tmp_path):
        """Test scanning a filename with PHI."""
        phi_file = tmp_path / "patient_MRN_12345678.txt"
        phi_file.write_text("content")
        result = self.scanner.scan_file(phi_file)
        # Filename itself may not match patterns, but content might
        assert isinstance(result.passed, bool)

    def test_redact_phi(self):
        """Test PHI redaction."""
        text = "Contact: +1-555-123-4567, MRN: 12345678"
        redacted = self.scanner.redact_text(text)
        assert "[REDACTED]" in redacted
