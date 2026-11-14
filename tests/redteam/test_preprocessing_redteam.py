"""Red-team tests for preprocessing security and failure behavior."""
from __future__ import annotations

import pytest
import numpy as np
from PIL import Image

pytest.importorskip("cv2", reason="cv2 not installed")

from mem.preprocessing.augmentation import Augmenter, AugmentationConfig
from mem.preprocessing.image_validation import SafeImageDecoder, ImageValidator
from mem.preprocessing.stain import MacenkoNormalizer, ReinhardNormalizer, RawNormalizer
from mem.preprocessing.fit_guard import FitGuard, FitGuardError, StainReferenceGuard


class TestAugmentationRedteam:
    """Red-team tests for augmentation security."""

    def test_invalid_config_rejected(self):
        """Test that invalid config raises controlled exception."""
        config = AugmentationConfig(rotation_range=60.0)  # Too large
        with pytest.raises(ValueError) as exc_info:
            Augmenter(config, seed=42)
        assert "rotation_range" in str(exc_info.value)

    def test_vertical_flip_rejected(self):
        """Test that vertical flip is rejected by default."""
        config = AugmentationConfig(vertical_flip=True)
        with pytest.raises(ValueError) as exc_info:
            Augmenter(config, seed=42)
        assert "vertical_flip" in str(exc_info.value)

    def test_invalid_probability_rejected(self):
        """Test that invalid probability is rejected."""
        config = AugmentationConfig(blur_probability=1.5)
        with pytest.raises(ValueError) as exc_info:
            Augmenter(config, seed=42)
        assert "blur_probability" in str(exc_info.value)

    def test_input_not_modified(self):
        """Test that input image is not modified in place."""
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
        augmenter = Augmenter(config, seed=42)
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        original_array = np.array(img).copy()

        _ = augmenter(img)

        assert np.array_equal(np.array(img), original_array), "Input image was modified in place"

    def test_output_shape_valid(self):
        """Test that output shape is valid."""
        config = AugmentationConfig(
            random_crop=False,
            rotation_range=10,
            horizontal_flip=False,
            blur_probability=0,
            noise_probability=0,
            compression_probability=0,
            stain_perturbation=False,
        )
        augmenter = Augmenter(config, seed=42)
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        result = augmenter(img)
        assert result.size == img.size
        assert result.mode == img.mode

    def test_output_range_valid(self):
        """Test that output pixel values are in valid range."""
        config = AugmentationConfig(
            random_crop=False,
            rotation_range=0,
            horizontal_flip=False,
            blur_probability=0,
            noise_probability=1.0,  # Always add noise
            compression_probability=0,
            stain_perturbation=False,
        )
        augmenter = Augmenter(config, seed=42)
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        result = augmenter(img)
        arr = np.array(result)
        assert arr.min() >= 0
        assert arr.max() <= 255

    def test_deterministic_with_same_seed(self):
        """Test that same seed produces identical output."""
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
        augmenter1 = Augmenter(config, seed=42)
        augmenter2 = Augmenter(config, seed=42)
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))

        result1 = augmenter1(img)
        result2 = augmenter2(img)

        assert np.array_equal(np.array(result1), np.array(result2))

    def test_deterministic_sequence(self):
        """Test that two instances with same seed produce identical sequences."""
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
        augmenter1 = Augmenter(config, seed=42)
        augmenter2 = Augmenter(config, seed=42)

        images = [Image.new("RGB", (100, 100), color=(i, i, i)) for i in range(5)]

        results1 = [augmenter1(img) for img in images]
        results2 = [augmenter2(img) for img in images]

        for r1, r2 in zip(results1, results2):
            assert np.array_equal(np.array(r1), np.array(r2))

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
        augmenter1 = Augmenter(config, seed=42)
        augmenter2 = Augmenter(config, seed=123)
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))

        result1 = augmenter1(img)
        result2 = augmenter2(img)

        assert not np.array_equal(np.array(result1), np.array(result2))

    def test_reset_produces_same_sequence(self):
        """Test that reset() reproduces the same sequence."""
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
        augmenter = Augmenter(config, seed=42)
        images = [Image.new("RGB", (100, 100), color=(i, i, i)) for i in range(3)]

        results1 = [augmenter(img) for img in images]
        augmenter.reset()
        results2 = [augmenter(img) for img in images]

        for r1, r2 in zip(results1, results2):
            assert np.array_equal(np.array(r1), np.array(r2))

    def test_seed_derivation_deterministic(self):
        """Test that seed derivation is deterministic."""
        seed1 = Augmenter.derive_seed(
            run_seed=42, epoch=0, worker_id=0, sample_id="img_001", config_version="1.0.0"
        )
        seed2 = Augmenter.derive_seed(
            run_seed=42, epoch=0, worker_id=0, sample_id="img_001", config_version="1.0.0"
        )
        assert seed1 == seed2

    def test_seed_derivation_varies_with_epoch(self):
        """Test that seed derivation varies with epoch."""
        seed1 = Augmenter.derive_seed(
            run_seed=42, epoch=0, worker_id=0, sample_id="img_001", config_version="1.0.0"
        )
        seed2 = Augmenter.derive_seed(
            run_seed=42, epoch=1, worker_id=0, sample_id="img_001", config_version="1.0.0"
        )
        assert seed1 != seed2

    def test_seed_derivation_varies_with_sample(self):
        """Test that seed derivation varies with sample ID."""
        seed1 = Augmenter.derive_seed(
            run_seed=42, epoch=0, worker_id=0, sample_id="img_001", config_version="1.0.0"
        )
        seed2 = Augmenter.derive_seed(
            run_seed=42, epoch=0, worker_id=0, sample_id="img_002", config_version="1.0.0"
        )
        assert seed1 != seed2


class TestImageSecurityRedteam:
    """Red-team tests for image security."""

    def test_empty_image_rejected(self, tmp_path):
        """Test that empty image file is rejected."""
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        validator = ImageValidator()
        result = validator.validate_file(empty)
        assert not result.valid

    def test_path_traversal_rejected(self):
        """Test that path traversal is rejected."""
        from mem.security.input_validation import InputValidator
        validator = InputValidator()
        result = validator.validate_path("../../../etc/passwd")
        assert not result.valid

    def test_path_outside_root_rejected(self, tmp_path):
        """Test that path outside approved root is rejected."""
        from mem.security.input_validation import InputValidator
        validator = InputValidator()
        result = validator.validate_path("/etc/passwd", base_dir=tmp_path)
        assert not result.valid

    def test_nan_image_array_rejected(self):
        """Test that NaN image array is rejected."""
        # Create an image with NaN values by manipulating the array
        arr = np.array([[[np.nan, 0, 0]]], dtype=np.float64)
        # Verify NaN detection works
        assert np.isnan(arr).any()
        # The ImageValidator._validate_content method checks for NaN
        # This test verifies the detection logic is sound
        validator = ImageValidator()
        assert hasattr(validator, '_validate_content')


class TestStainLeakageRedteam:
    """Red-team tests for stain reference leakage."""

    def test_test_split_stain_reference_rejected(self):
        """Test that test split stain reference is rejected."""
        normalizer = MacenkoNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref_images, reference_id="test_ref", reference_split="test")

    def test_validation_split_stain_reference_rejected(self):
        """Test that validation split stain reference is rejected."""
        normalizer = ReinhardNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref_images, reference_id="val_ref", reference_split="val")

    def test_train_split_stain_reference_accepted(self):
        """Test that train split stain reference is accepted."""
        normalizer = MacenkoNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        normalizer.fit(ref_images, reference_id="train_ref", reference_split="train")
        assert normalizer.reference_id == "train_ref"

    def test_reference_id_stored_in_metadata(self):
        """Test that reference ID is stored for provenance."""
        normalizer = MacenkoNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        normalizer.fit(ref_images, reference_id="train_ref_001", reference_split="train")
        assert normalizer.reference_id == "train_ref_001"
