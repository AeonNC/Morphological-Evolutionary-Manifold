"""Unit tests for image quality control."""
from __future__ import annotations

import pytest
from PIL import Image

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

from mem.preprocessing.qc import ImageQC, QCResult

requires_numpy = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")


class TestImageQC:
    """Test image quality control."""

    def setup_method(self):
        self.qc = ImageQC()

    @requires_numpy
    def test_compute_all(self):
        """Test computing all QC metrics."""
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        result = self.qc.compute_all(img)
        assert result.width == 100
        assert result.height == 100
        assert result.aspect_ratio == 1.0

    @requires_numpy
    def test_blur_score(self):
        """Test blur score computation."""
        # Sharp image
        arr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        sharp_score = self.qc.compute_blur_score(arr)

        # Blurry image
        blurry_arr = np.ones((100, 100, 3), dtype=np.uint8) * 128
        blurry_score = self.qc.compute_blur_score(blurry_arr)

        assert sharp_score > blurry_score

    @requires_numpy
    def test_brightness(self):
        """Test brightness computation."""
        # Dark image
        dark = np.zeros((100, 100, 3), dtype=np.uint8)
        dark_brightness = self.qc.compute_brightness(dark)

        # Bright image
        bright = np.ones((100, 100, 3), dtype=np.uint8) * 255
        bright_brightness = self.qc.compute_brightness(bright)

        assert dark_brightness < bright_brightness

    @requires_numpy
    def test_contrast(self):
        """Test contrast computation."""
        # Low contrast
        low_contrast = np.ones((100, 100, 3), dtype=np.uint8) * 128
        low_score = self.qc.compute_contrast(low_contrast)

        # High contrast
        high_contrast = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        high_score = self.qc.compute_contrast(high_contrast)

        assert low_score < high_score

    @requires_numpy
    def test_background_fraction(self):
        """Test background fraction computation."""
        # Mostly background
        bg = np.ones((100, 100, 3), dtype=np.uint8) * 255
        bg_fraction = self.qc.compute_background_fraction(bg)
        assert bg_fraction > 0.9

        # No background
        no_bg = np.zeros((100, 100, 3), dtype=np.uint8)
        no_bg_fraction = self.qc.compute_background_fraction(no_bg)
        assert no_bg_fraction < 0.1

    def test_qc_thresholds(self):
        """Test QC threshold checking."""
        result = QCResult()
        result.blur_score = 50  # Low blur
        result.brightness_score = 10  # Very dark
        result.contrast_score = 30
        result.background_fraction = 0.5

        self.qc._check_thresholds(result)
        assert "LOW_BLUR" in result.flags
        assert "VERY_DARK" in result.flags

    def test_qc_passed(self):
        """Test QC passed check."""
        result = QCResult()
        result.flags = ["LOW_BLUR"]
        assert self.qc.qc_passed(result)

        result.flags = ["VERY_DARK"]
        assert not self.qc.qc_passed(result)
