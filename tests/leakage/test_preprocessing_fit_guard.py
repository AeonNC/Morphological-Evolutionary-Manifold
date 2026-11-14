"""Leakage tests for preprocessing fit guard."""
from __future__ import annotations

import pytest
import numpy as np
from PIL import Image

pytest.importorskip("cv2", reason="cv2 not installed")

from mem.preprocessing.fit_guard import FitGuard, FitGuardError, StainReferenceGuard
from mem.preprocessing.stain import MacenkoNormalizer, ReinhardNormalizer


class TestFitGuard:
    """Test fit guard functionality."""

    def test_fit_on_train_allowed(self):
        """Test that fit on train split is allowed."""
        guard = FitGuard(split_lock_id="lock_123")
        guard.validate_fit_split("train")  # Should not raise

    def test_fit_on_val_rejected(self):
        """Test that fit on validation split is rejected."""
        guard = FitGuard(split_lock_id="lock_123")
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_fit_split("val")
        assert "val" in str(exc_info.value)
        assert "train" in str(exc_info.value)

    def test_fit_on_test_rejected(self):
        """Test that fit on test split is rejected."""
        guard = FitGuard(split_lock_id="lock_123")
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_fit_split("test")
        assert "test" in str(exc_info.value)

    def test_fit_on_mixed_rejected(self):
        """Test that fit on train+test mixed is rejected."""
        guard = FitGuard(split_lock_id="lock_123")
        with pytest.raises(FitGuardError):
            guard.validate_fit_split("train+test")

    def test_transform_before_fit_rejected(self):
        """Test that transform before fit is rejected."""
        guard = FitGuard(split_lock_id="lock_123")
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_transform_split("val")
        assert "not been fit" in str(exc_info.value)

    def test_transform_after_fit_allowed(self):
        """Test that transform after fit is allowed."""
        guard = FitGuard(split_lock_id="lock_123")
        guard.record_fit(record_ids=["r1", "r2"], fitted_object={"mean": 0})
        guard.validate_transform_split("val")  # Should not raise
        guard.validate_transform_split("test")  # Should not raise

    def test_unknown_record_ids_rejected(self):
        """Test that unknown record IDs are rejected in strict mode."""
        guard = FitGuard(
            split_lock_id="lock_123",
            strict=True,
            train_record_ids={"r1", "r2", "r3"},
        )
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_fit_record_ids(["r1", "r4", "r5"])
        assert "unknown" in str(exc_info.value).lower() or "non-train" in str(exc_info.value).lower()

    def test_provenance_recorded(self):
        """Test that fit provenance is recorded."""
        guard = FitGuard(split_lock_id="lock_123")
        provenance = guard.record_fit(
            record_ids=["r1", "r2", "r3"],
            fitted_object={"mean": 0.5},
            config={"method": "standard"},
        )
        assert provenance.fit_split == "train"
        assert provenance.record_count == 3
        assert provenance.split_lock_id == "lock_123"
        assert guard.verify()


class TestStainReferenceGuard:
    """Test stain reference leakage guard."""

    def test_train_reference_accepted(self):
        """Test that train reference is accepted."""
        guard = StainReferenceGuard(split_lock_id="lock_123")
        guard.validate_reference_id("ref_001", "train")  # Should not raise

    def test_validation_reference_rejected(self):
        """Test that validation reference is rejected."""
        guard = StainReferenceGuard(split_lock_id="lock_123")
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_reference_id("ref_001", "val")
        assert "val" in str(exc_info.value)

    def test_test_reference_rejected(self):
        """Test that test reference is rejected."""
        guard = StainReferenceGuard(split_lock_id="lock_123")
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_reference_id("ref_001", "test")
        assert "test" in str(exc_info.value)

    def test_non_manifest_reference_rejected(self):
        """Test that non-manifest reference is rejected in strict mode."""
        guard = StainReferenceGuard(
            split_lock_id="lock_123",
            strict=True,
            train_record_ids={"ref_001", "ref_002"},
        )
        with pytest.raises(FitGuardError) as exc_info:
            guard.validate_reference_id("ref_999", "train")
        assert "not in the training manifest" in str(exc_info.value)

    def test_macenko_fit_with_test_reference_rejected(self):
        """Test that Macenko fit with test reference is rejected."""
        normalizer = MacenkoNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref_images, reference_id="test_ref", reference_split="test")

    def test_reinhard_fit_with_val_reference_rejected(self):
        """Test that Reinhard fit with val reference is rejected."""
        normalizer = ReinhardNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref_images, reference_id="val_ref", reference_split="val")

    def test_macenko_fit_with_train_reference_accepted(self):
        """Test that Macenko fit with train reference is accepted."""
        normalizer = MacenkoNormalizer()
        ref_images = [Image.new("RGB", (50, 50), color=(200, 100, 50))]
        # Should not raise
        normalizer.fit(ref_images, reference_id="train_ref", reference_split="train")
        assert normalizer.reference_id == "train_ref"
