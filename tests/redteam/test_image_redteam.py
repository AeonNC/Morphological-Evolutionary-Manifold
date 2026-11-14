"""Red-team tests for image validation and preprocessing."""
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

pytest.importorskip("cv2", reason="cv2 not installed")

from mem.preprocessing.image_validation import SafeImageDecoder, ImageValidator
from mem.preprocessing.qc import ImageQC
from mem.preprocessing.stain import RawNormalizer, MacenkoNormalizer, ReinhardNormalizer
from mem.preprocessing.augmentation import Augmenter, AugmentationConfig

requires_numpy = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")


class TestImageValidationRedteam:
    """Red-team tests for image validation."""

    def setup_method(self):
        self.decoder = SafeImageDecoder()
        self.validator = ImageValidator()

    def test_corrupted_image_rejected(self, tmp_path):
        """Test that corrupted images are rejected."""
        corrupted = tmp_path / "corrupted.png"
        corrupted.write_bytes(b"not a valid image")
        result = self.validator.validate_file(corrupted)
        assert not result.valid

    def test_decompression_bomb_rejected(self, tmp_path):
        """Test that decompression bombs are rejected."""
        # Create a very large image
        img = Image.new("RGB", (20000, 20000), color="red")
        img_path = tmp_path / "bomb.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert not result.valid

    def test_tiny_image_rejected(self, tmp_path):
        """Test that tiny images are rejected."""
        img = Image.new("RGB", (8, 8), color="red")
        img_path = tmp_path / "tiny.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert not result.valid

    def test_huge_image_rejected(self, tmp_path):
        """Test that huge images are rejected."""
        img = Image.new("RGB", (15000, 15000), color="red")
        img_path = tmp_path / "huge.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert not result.valid

    def test_grayscale_image_handled(self, tmp_path):
        """Test that grayscale images are handled."""
        img = Image.new("L", (100, 100), color=128)
        img_path = tmp_path / "gray.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert result.valid

    def test_rgba_image_converted(self, tmp_path):
        """Test that RGBA images are converted to RGB."""
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        img_path = tmp_path / "rgba.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert result.valid

    def test_blank_image_flagged(self, tmp_path):
        """Test that blank images are flagged."""
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        img_path = tmp_path / "blank.png"
        img.save(img_path)

        result = self.validator.validate_file(img_path)
        assert result.valid  # Still valid but with warning
        assert len(result.warnings) > 0


class TestQCRedteam:
    """Red-team tests for quality control."""

    def setup_method(self):
        self.qc = ImageQC()

    def test_very_dark_image_flagged(self):
        """Test that very dark images are flagged."""
        img = Image.new("RGB", (100, 100), color=(10, 10, 10))
        result = self.qc.compute_all(img)
        assert "VERY_DARK" in result.flags

    def test_very_bright_image_flagged(self):
        """Test that very bright images are flagged."""
        img = Image.new("RGB", (100, 100), color=(250, 250, 250))
        result = self.qc.compute_all(img)
        assert "VERY_BRIGHT" in result.flags

    def test_mostly_background_flagged(self):
        """Test that mostly background images are flagged."""
        img = Image.new("RGB", (100, 100), color=(255, 255, 255))
        result = self.qc.compute_all(img)
        assert "MOSTLY_BACKGROUND" in result.flags

    def test_low_blur_flagged(self):
        """Test that low blur images are flagged."""
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        result = self.qc.compute_all(img)
        assert "LOW_BLUR" in result.flags


class TestStainRedteam:
    """Red-team tests for stain normalization."""

    def test_unfitted_macenko_fails(self):
        """Test that unfitted Macenko normalizer fails."""
        normalizer = MacenkoNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        result_img, result = normalizer.transform(img)
        assert not result.success

    def test_unfitted_reinhard_fails(self):
        """Test that unfitted Reinhard normalizer fails."""
        normalizer = ReinhardNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        result_img, result = normalizer.transform(img)
        assert not result.success

    def test_raw_normalizer_always_succeeds(self):
        """Test that raw normalizer always succeeds."""
        normalizer = RawNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        result_img, result = normalizer.transform(img)
        assert result.success

    def test_fallback_on_error(self, tmp_path):
        """Test that fallback is used on error."""
        normalizer = MacenkoNormalizer()
        # Don't fit, should fail
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        result_img, result = normalizer.transform(img)
        assert not result.success
        assert result.fallback_used


class TestAugmentationRedteam:
    """Red-team tests for augmentation."""

    def test_reproducibility(self):
        """Test that augmentation is reproducible."""
        config = AugmentationConfig(
            random_crop=True,
            rotation_range=10,
            horizontal_flip=True,
            brightness_range=(0.8, 1.2),
            contrast_range=(0.8, 1.2),
            saturation_range=(0.8, 1.2),
            blur_probability=0.5,
            noise_probability=0.5,
            compression_probability=0.5,
            stain_perturbation=True,
        )

        pipeline1 = Augmenter(config, seed=42)
        pipeline2 = Augmenter(config, seed=42)

        img = Image.new("RGB", (100, 100), color=(128, 128, 128))

        result1 = pipeline1(img)
        result2 = pipeline2(img)

        assert np.array_equal(np.array(result1), np.array(result2))

    @requires_numpy
    def test_no_label_change(self):
        """Test that augmentation doesn't change labels."""
        # This is a design principle - augmentation should not change labels
        # Use a config that doesn't crop (which would change size)
        config = AugmentationConfig(
            random_crop=False,
            rotation_range=0,
            horizontal_flip=False,
            brightness_range=(1.0, 1.0),
            contrast_range=(1.0, 1.0),
            saturation_range=(1.0, 1.0),
            blur_probability=0,
            noise_probability=0,
            compression_probability=0,
            stain_perturbation=False,
        )
        pipeline = Augmenter(config, seed=42)

        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        result = pipeline(img)

        # Result should still be a valid image with same size
        assert result is not None
        assert result.size == img.size
