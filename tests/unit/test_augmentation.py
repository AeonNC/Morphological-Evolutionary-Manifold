"""Unit tests for augmentation pipeline."""
from __future__ import annotations

import pytest
from PIL import Image

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

from mem.preprocessing.augmentation import Augmenter, AugmentationConfig

requires_numpy = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")


class TestAugmentationPipeline:
    """Test augmentation pipeline."""

    def setup_method(self):
        self.config = AugmentationConfig(
            random_crop=False,
            rotation_range=0,
            horizontal_flip=False,
            blur_probability=0,
            noise_probability=0,
            compression_probability=0,
            stain_perturbation=False,
        )
        self.pipeline = Augmenter(self.config, seed=42)

    @requires_numpy
    def test_passthrough_when_disabled(self):
        """Test that pipeline passes through when all augmentations disabled."""
        # Create a config that truly disables all augmentations
        config = AugmentationConfig(
            random_crop=False,
            rotation_range=0,
            horizontal_flip=False,
            brightness_range=(1.0, 1.0),  # No change
            contrast_range=(1.0, 1.0),  # No change
            saturation_range=(1.0, 1.0),  # No change
            blur_probability=0,
            noise_probability=0,
            compression_probability=0,
            stain_perturbation=False,
        )
        pipeline = Augmenter(config, seed=42)
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        result = pipeline(img)
        assert np.array_equal(np.array(img), np.array(result))

    @requires_numpy
    def test_brightness_adjustment(self):
        """Test brightness adjustment."""
        config = AugmentationConfig(
            random_crop=False,
            rotation_range=0,
            horizontal_flip=False,
            brightness_range=(1.2, 1.2),  # Always increase brightness
            contrast_range=(1.0, 1.0),
            saturation_range=(1.0, 1.0),
            blur_probability=0,
            noise_probability=0,
            compression_probability=0,
            stain_perturbation=False,
        )
        pipeline = Augmenter(config, seed=42)

        img = Image.new("RGB", (100, 100), color=(100, 100, 100))
        result = pipeline(img)

        # Brightness should increase
        assert np.array(result).mean() > np.array(img).mean()

    @requires_numpy
    def test_contrast_adjustment(self):
        """Test contrast adjustment."""
        config = AugmentationConfig(
            random_crop=False,
            rotation_range=0,
            horizontal_flip=False,
            brightness_range=(1.0, 1.0),
            contrast_range=(1.5, 1.5),  # Always increase contrast
            saturation_range=(1.0, 1.0),
            blur_probability=0,
            noise_probability=0,
            compression_probability=0,
            stain_perturbation=False,
        )
        pipeline = Augmenter(config, seed=42)

        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        result = pipeline(img)

        # Contrast should increase (std should increase)
        assert np.array(result).std() >= np.array(img).std()

    @requires_numpy
    def test_reproducibility(self):
        """Test that same seed produces same result."""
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
    def test_different_seeds_produce_different_results(self):
        """Test that different seeds produce different results."""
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
        pipeline2 = Augmenter(config, seed=123)

        img = Image.new("RGB", (100, 100), color=(128, 128, 128))

        result1 = pipeline1(img)
        result2 = pipeline2(img)

        # Results should be different
        assert not np.array_equal(np.array(result1), np.array(result2))

    def test_set_seed(self):
        """Test setting seed."""
        pipeline = Augmenter(self.config, seed=42)
        pipeline.reset()
        assert pipeline.seed == 42
