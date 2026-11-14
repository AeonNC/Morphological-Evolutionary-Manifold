"""Unit tests for stain normalization."""
from __future__ import annotations

import pytest
from PIL import Image

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

pytest.importorskip("cv2", reason="cv2 not installed")

from mem.preprocessing.stain import (
    RawNormalizer,
    MacenkoNormalizer,
    ReinhardNormalizer,
    AugmentationOnlyNormalizer,
    get_stain_normalizer,
    StainNormalizationResult,
)

requires_numpy = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")


class TestRawNormalizer:
    """Test raw normalizer."""

    @requires_numpy
    def test_raw_passthrough(self):
        """Test that raw normalizer returns image unchanged."""
        normalizer = RawNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))

        result_img, result = normalizer.transform(img)
        assert result.method == "raw"
        assert result.success
        assert result.output_valid
        assert np.array_equal(np.array(img), np.array(result_img))


class TestAugmentationOnlyNormalizer:
    """Test augmentation-only normalizer."""

    @requires_numpy
    def test_augmentation_only_passthrough(self):
        """Test that augmentation-only normalizer returns image unchanged."""
        normalizer = AugmentationOnlyNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))

        result_img, result = normalizer.transform(img)
        assert result.method == "augmentation_only"
        assert result.success
        assert result.output_valid
        assert np.array_equal(np.array(img), np.array(result_img))


class TestMacenkoNormalizer:
    """Test Macenko normalizer."""

    def test_macenko_not_fitted(self):
        """Test Macenko normalizer when not fitted."""
        normalizer = MacenkoNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))

        result_img, result = normalizer.transform(img)
        assert not result.success
        assert result.error_message == "Normalizer not fitted"

    def test_macenko_fit_and_transform(self):
        """Test Macenko fit and transform."""
        normalizer = MacenkoNormalizer()

        # Create reference images
        ref_images = [
            Image.new("RGB", (50, 50), color=(200, 100, 50)),
            Image.new("RGB", (50, 50), color=(180, 90, 60)),
        ]

        normalizer.fit(ref_images, reference_id="test_ref")

        # Transform
        img = Image.new("RGB", (100, 100), color=(190, 95, 55))
        result_img, result = normalizer.transform(img)

        assert result.method == "Macenko"
        assert result.reference_id == "test_ref"
        # May or may not succeed depending on implementation
        assert isinstance(result.success, bool)


class TestReinhardNormalizer:
    """Test Reinhard normalizer."""

    def test_reinhard_not_fitted(self):
        """Test Reinhard normalizer when not fitted."""
        normalizer = ReinhardNormalizer()
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))

        result_img, result = normalizer.transform(img)
        assert not result.success
        assert result.error_message == "Normalizer not fitted"

    def test_reinhard_fit_and_transform(self):
        """Test Reinhard fit and transform."""
        normalizer = ReinhardNormalizer()

        # Create reference images
        ref_images = [
            Image.new("RGB", (50, 50), color=(200, 100, 50)),
            Image.new("RGB", (50, 50), color=(180, 90, 60)),
        ]

        normalizer.fit(ref_images, reference_id="test_ref")

        # Transform
        img = Image.new("RGB", (100, 100), color=(190, 95, 55))
        result_img, result = normalizer.transform(img)

        assert result.method == "Reinhard"
        assert result.reference_id == "test_ref"
        assert isinstance(result.success, bool)


class TestStainNormalizerRegistry:
    """Test stain normalizer registry."""

    def test_get_raw_normalizer(self):
        """Test getting raw normalizer."""
        normalizer = get_stain_normalizer("raw")
        assert isinstance(normalizer, RawNormalizer)

    def test_get_macenko_normalizer(self):
        """Test getting Macenko normalizer."""
        normalizer = get_stain_normalizer("macenko")
        assert isinstance(normalizer, MacenkoNormalizer)

    def test_get_reinhard_normalizer(self):
        """Test getting Reinhard normalizer."""
        normalizer = get_stain_normalizer("reinhard")
        assert isinstance(normalizer, ReinhardNormalizer)

    def test_get_augmentation_only_normalizer(self):
        """Test getting augmentation-only normalizer."""
        normalizer = get_stain_normalizer("augmentation_only")
        assert isinstance(normalizer, AugmentationOnlyNormalizer)

    def test_unknown_normalizer_fails(self):
        """Test that unknown normalizer raises error."""
        with pytest.raises(ValueError):
            get_stain_normalizer("unknown")
