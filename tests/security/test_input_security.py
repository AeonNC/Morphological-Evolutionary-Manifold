"""Security tests for input validation."""
from __future__ import annotations

from pathlib import Path

import pytest

from mem.security.input_validation import InputValidator


class TestInputSecurity:
    """Test input validation security."""

    def setup_method(self):
        self.validator = InputValidator()

    def test_path_traversal_blocked(self):
        """Test that path traversal is blocked."""
        result = self.validator.validate_path("../etc/passwd")
        assert not result.valid

    def test_null_bytes_blocked(self):
        """Test that null bytes are blocked."""
        result = self.validator.validate_path("file\x00.txt")
        assert not result.valid

    def test_command_injection_blocked(self):
        """Test that command injection is blocked."""
        result = self.validator.validate_metadata_string("; rm -rf /")
        assert not result.valid

    def test_safe_path_passes(self):
        """Test that safe paths pass."""
        result = self.validator.validate_path("data/raw/image.png")
        assert result.valid

    def test_safe_metadata_passes(self):
        """Test that safe metadata passes."""
        result = self.validator.validate_metadata_string("normal_metadata_value")
        assert result.valid

    def test_image_validation(self, tmp_path):
        """Test image file validation."""
        # Create a valid image
        from PIL import Image
        img = Image.new("RGB", (100, 100), color="red")
        img_path = tmp_path / "test.png"
        img.save(img_path)

        result = self.validator.validate_image_file(img_path)
        assert result.valid

    def test_invalid_image_extension(self, tmp_path):
        """Test that invalid image extensions are rejected."""
        test_file = tmp_path / "test.exe"
        test_file.write_text("not an image")
        result = self.validator.validate_image_file(test_file)
        assert not result.valid

    def test_corrupted_image(self, tmp_path):
        """Test that corrupted images are rejected."""
        test_file = tmp_path / "corrupted.png"
        test_file.write_bytes(b"not a valid image")
        result = self.validator.validate_image_file(test_file)
        assert not result.valid
