"""Unit tests for privacy scanner."""
from __future__ import annotations

from pathlib import Path

from mem.privacy.scanner import PrivacyScanner


class TestPrivacyScanner:
    """Test privacy scanner functionality."""

    def setup_method(self):
        self.scanner = PrivacyScanner()

    def test_clean_text_passes(self):
        """Test that clean text passes scanning."""
        text = "This is a research dataset with 1000 images."
        result = self.scanner.scan_text(text)
        assert result.passed
        assert len(result.detections) == 0

    def test_phone_number_detected(self):
        """Test that phone numbers are detected."""
        text = "Contact: +1-555-123-4567"
        result = self.scanner.scan_text(text)
        assert not result.passed
        assert any(d.pattern_type == "Phone" for d in result.detections)

    def test_email_detected(self):
        """Test that emails are detected."""
        text = "Email: patient@hospital.com"
        result = self.scanner.scan_text(text)
        assert not result.passed
        assert any(d.pattern_type == "Email" for d in result.detections)

    def test_mrn_detected(self):
        """Test that MRNs are detected."""
        text = "MRN: 12345678"
        result = self.scanner.scan_text(text)
        assert not result.passed
        assert any(d.pattern_type == "MRN" for d in result.detections)

    def test_dob_detected(self):
        """Test that DOBs are detected."""
        text = "DOB: 01/15/1985"
        result = self.scanner.scan_text(text)
        assert not result.passed
        assert any(d.pattern_type == "DOB" for d in result.detections)

    def test_ssn_detected(self):
        """Test that SSNs are detected."""
        text = "SSN: 123-45-6789"
        result = self.scanner.scan_text(text)
        assert not result.passed
        assert any(d.pattern_type == "SSN" for d in result.detections)

    def test_patient_id_detected(self):
        """Test that patient IDs are detected."""
        text = "Patient ID: ABC12345"
        result = self.scanner.scan_text(text)
        assert not result.passed
        assert any(d.pattern_type == "Patient ID" for d in result.detections)

    def test_scan_file(self, tmp_path):
        """Test scanning a file."""
        test_file = tmp_path / "metadata.txt"
        test_file.write_text("Patient MRN: 12345678")
        result = self.scanner.scan_file(test_file)
        assert not result.passed

    def test_scan_directory(self, tmp_path):
        """Test scanning a directory."""
        (tmp_path / "clean.txt").write_text("Clean text")
        (tmp_path / "phi.txt").write_text("MRN: 12345678")
        result = self.scanner.scan_directory(tmp_path)
        assert not result.passed

    def test_redact_text(self):
        """Test text redaction."""
        text = "Contact: +1-555-123-4567, MRN: 12345678"
        redacted = self.scanner.redact_text(text)
        assert "[REDACTED]" in redacted
        assert "555-123-4567" not in redacted
        assert "12345678" not in redacted

    def test_to_json(self):
        """Test JSON serialization."""
        text = "MRN: 12345678"
        result = self.scanner.scan_text(text)
        json_str = self.scanner.to_json(result)
        assert "MRN" in json_str
        assert '"passed": false' in json_str
