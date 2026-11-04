"""Unit tests for image validation."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

from mem.preprocessing.image_validation import SafeImageDecoder, ImageValidator, ImageValidationResult

requires_numpy = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")


class TestSafeImageDecoder:
    """Test safe image decoder."""

    def setup_method(self):
        self.decoder = SafeImageDecoder()

    def test_decode_valid_image(self, tmp_path):
        """Test decoding a valid image."""
        img = Image.new("RGB", (100, 100), color="red")
        img_path = tmp_path / "test.png"
        img.save(img_path)

        decoded, result = self.decoder.decode(img_path)
        assert decoded is not None
        assert result.valid
        assert result.metadata["width"] == 100
        assert result.metadata["height"] == 100

    def test_decode_nonexistent_file(self):
        """Test decoding a nonexistent file."""
        decoded, result = self.decoder.decode(Path("nonexistent.png"))
        assert decoded is None
        assert not result.valid

    def test_decode_invalid_extension(self, tmp_path):
        """Test decoding a file with invalid extension."""
        test_file = tmp_path / "test.exe"
        test_file.write_text("not an image")
        decoded, result = self.decoder.decode(test_file)
        assert decoded is None
        assert not result.valid

    def test_decode_corrupted_image(self, tmp_path):
        """Test decoding a corrupted image."""
        test_file = tmp_path / "corrupted.png"
        test_file.write_bytes(b"not a valid image")
        decoded, result = self.decoder.decode(test_file)
        assert decoded is None
        assert not result.valid

    def test_decode_tiny_image(self, tmp_path):
        """Test decoding a tiny image."""
        img = Image.new("RGB", (8, 8), color="red")
        img_path = tmp_path / "tiny.png"
        img.save(img_path)

        decoded, result = self.decoder.decode(img_path)
        assert decoded is None
        assert not result.valid
        assert any("too small" in e for e in result.errors)

    def test_decode_grayscale_conversion(self, tmp_path):
        """Test that grayscale images are handled."""
        img = Image.new("L", (100, 100), color=128)
        img_path = tmp_path / "gray.png"
        img.save(img_path)

        decoded, result = self.decoder.decode(img_path)
        assert decoded is not None
        assert result.valid

    def test_decode_rgba_conversion(self, tmp_path):
        """Test that RGBA images are converted to RGB."""
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        img_path = tmp_path / "rgba.png"
        img.save(img_path)

        decoded, result = self.decoder.decode(img_path)
        assert decoded is not None
        assert result.valid
        assert decoded.mode == "RGB"

    def test_compute_hash(self, tmp_path):
        """Test hash computation."""
        img = Image.new("RGB", (100, 100), color="red")
        img_path = tmp_path / "test.png"
        img.save(img_path)

        hash1 = self.decoder.compute_hash(img_path)
        hash2 = self.decoder.compute_hash(img_path)
        assert hash1 == hash2
        assert len(hash1) == 64

    def test_strip_exif(self):
        """Test EXIF stripping."""
        img = Image.new("RGB", (100, 100), color="red")
        clean = self.decoder.strip_exif(img)
        assert clean is not None
        assert clean.size == img.size


class TestImageValidator:
    """Test image validator."""

    def setup_method(self):
        self.validator = ImageValidator()

    @requires_numpy
    def test_validate_valid_image(self, tmp_path):
        """Test validating a valid image."""
        img = Image.new("RGB", (100, 100), color="red")
        img_path = tmp_path / "test.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert result.valid

    @requires_numpy
    def test_validate_directory(self, tmp_path):
        """Test validating a directory."""
        # Create valid images
        for i in range(3):
            img = Image.new("RGB", (100, 100), color="red")
            img.save(tmp_path / f"test_{i}.png")

        # Create invalid file
        (tmp_path / "invalid.txt").write_text("not an image")

        valid, invalid, errors = self.validator.validate_directory(tmp_path)
        assert valid == 3
        assert invalid == 0

    @requires_numpy
    def test_validate_blank_image(self, tmp_path):
        """Test validating a blank image."""
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        img_path = tmp_path / "blank.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        # Should have a warning but still be valid
        assert result.valid
        assert len(result.warnings) > 0
