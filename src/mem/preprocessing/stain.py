"""Stain normalization: Macenko, Reinhard, raw, augmentation-only.

Stain safety rules:
- Training-only reference images
- Reference ID logged
- Output range/shape validation
- Fallback explicitly logged
- Excessive failure rate blocks final run
- Normalization is treated as an ablation, not assumed superior
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

from PIL import Image

from mem.preprocessing.fit_guard import StainReferenceGuard, FitGuardError

logger = logging.getLogger(__name__)


@dataclass
class StainNormalizationResult:
    """Result of stain normalization."""
    success: bool = True
    method: str = ""
    reference_id: str = ""
    fallback_used: bool = False
    fallback_reason: str = ""
    error_message: str = ""
    output_valid: bool = False


class StainNormalizer:
    """Base class for stain normalizers."""

    def __init__(self) -> None:
        self.reference_id = ""
        self.reference_stats = {}

    def fit(self, reference_images: List[Image.Image], reference_id: str = "") -> None:
        """Fit normalizer on reference images (training data only)."""
        raise NotImplementedError

    def transform(self, img: Image.Image) -> Tuple[Image.Image, StainNormalizationResult]:
        """Transform an image."""
        raise NotImplementedError

    def _validate_output(self, img: Image.Image, original_shape: tuple) -> bool:
        """Validate output image."""
        if img is None:
            return False
        if img.size != original_shape:
            return False
        if not HAS_NUMPY:
            return True  # Skip numpy validation if not available
        arr = np.array(img)
        if np.isnan(arr).any() or np.isinf(arr).any():
            return False
        if arr.min() < 0 or arr.max() > 255:
            return False
        return True


class MacenkoNormalizer(StainNormalizer):
    """Macenko stain normalization.

    Reference: Macenko et al., "A method for normalizing histology slides for quantitative analysis"
    """

    def __init__(self) -> None:
        super().__init__()
        self.stain_matrix = None
        self.max_concentrations = None
        self.reference_guard = StainReferenceGuard()

    def fit(self, reference_images: List[Image.Image], reference_id: str = "", reference_split: str = "train") -> None:
        """Fit Macenko normalizer on reference images.

        Args:
            reference_images: List of reference images (must be from training split).
            reference_id: Identifier for the reference set.
            reference_split: Split the reference images belong to (must be "train").

        Raises:
            FitGuardError: If reference_split is not "train".
        """
        # Validate reference is from training split
        self.reference_guard.validate_reference_id(reference_id, reference_split)
        self.reference_id = reference_id

        # Collect all pixels from reference images
        all_pixels = []
        for img in reference_images:
            arr = np.array(img)
            if len(arr.shape) == 3:
                pixels = arr.reshape(-1, 3)
                all_pixels.append(pixels)

        if not all_pixels:
            raise ValueError("No reference images provided")

        all_pixels = np.vstack(all_pixels)

        # Compute stain matrix using SVD
        # Convert to optical density
        OD = -np.log((all_pixels.astype(float) + 1) / 256.0)

        # Remove transparent pixels
        OD = OD[~np.any(OD < 0.15, axis=1)]

        # SVD
        _, _, V = np.linalg.svd(OD, full_matrices=False)

        # Stain matrix
        self.stain_matrix = V[:2].T

        # Compute max concentrations
        concentrations = np.linalg.lstsq(self.stain_matrix, OD.T, rcond=None)[0]
        self.max_concentrations = np.percentile(concentrations, 99, axis=1)

        logger.info(f"Macenko normalizer fitted with reference_id={reference_id}")

    def transform(self, img: Image.Image) -> Tuple[Image.Image, StainNormalizationResult]:
        """Transform an image using Macenko normalization."""
        result = StainNormalizationResult(method="Macenko", reference_id=self.reference_id)

        if self.stain_matrix is None:
            result.success = False
            result.fallback_used = True
            result.fallback_reason = "Normalizer not fitted"
            result.error_message = "Normalizer not fitted"
            return img, result

        try:
            arr = np.array(img)
            original_shape = arr.shape

            # Convert to optical density
            OD = -np.log((arr.astype(float) + 1) / 256.0)
            OD = OD.reshape(-1, 3)

            # Compute concentrations
            concentrations = np.linalg.lstsq(self.stain_matrix, OD.T, rcond=None)[0]

            # Normalize concentrations
            concentrations = concentrations / self.max_concentrations[:, np.newaxis]

            # Reconstruct
            normalized_OD = self.stain_matrix @ concentrations
            normalized = np.exp(-normalized_OD * np.log(256)) - 1
            normalized = normalized.T.reshape(original_shape)
            normalized = np.clip(normalized, 0, 255).astype(np.uint8)

            normalized_img = Image.fromarray(normalized)

            # Validate output
            result.output_valid = self._validate_output(normalized_img, img.size)
            if not result.output_valid:
                result.success = False
                result.fallback_used = True
                result.fallback_reason = "Output validation failed"
                return img, result

            return normalized_img, result

        except Exception as e:
            result.success = False
            result.fallback_used = True
            result.fallback_reason = str(e)
            logger.warning(f"Macenko normalization failed: {e}, using fallback")
            return img, result


class ReinhardNormalizer(StainNormalizer):
    """Reinhard stain normalization.

    Reference: Reinhard et al., "Color transfer between images"
    """

    def __init__(self) -> None:
        super().__init__()
        self.target_mean = None
        self.target_std = None
        self.reference_guard = StainReferenceGuard()

    def fit(self, reference_images: List[Image.Image], reference_id: str = "", reference_split: str = "train") -> None:
        """Fit Reinhard normalizer on reference images.

        Args:
            reference_images: List of reference images (must be from training split).
            reference_id: Identifier for the reference set.
            reference_split: Split the reference images belong to (must be "train").

        Raises:
            FitGuardError: If reference_split is not "train".
        """
        # Validate reference is from training split
        self.reference_guard.validate_reference_id(reference_id, reference_split)
        self.reference_id = reference_id

        # Collect all pixels from reference images
        all_pixels = []
        for img in reference_images:
            arr = np.array(img)
            if len(arr.shape) == 3:
                pixels = arr.reshape(-1, 3)
                all_pixels.append(pixels)

        if not all_pixels:
            raise ValueError("No reference images provided")

        all_pixels = np.vstack(all_pixels)

        # Convert to LAB color space
        try:
            import cv2
            lab_pixels = cv2.cvtColor(all_pixels.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3)
            self.target_mean = lab_pixels.mean(axis=0)
            self.target_std = lab_pixels.std(axis=0)
        except ImportError:
            # Fallback: use RGB statistics
            self.target_mean = all_pixels.mean(axis=0)
            self.target_std = all_pixels.std(axis=0)

        logger.info(f"Reinhard normalizer fitted with reference_id={reference_id}")

    def transform(self, img: Image.Image) -> Tuple[Image.Image, StainNormalizationResult]:
        """Transform an image using Reinhard normalization."""
        result = StainNormalizationResult(method="Reinhard", reference_id=self.reference_id)

        if self.target_mean is None:
            result.success = False
            result.fallback_used = True
            result.fallback_reason = "Normalizer not fitted"
            result.error_message = "Normalizer not fitted"
            return img, result

        try:
            arr = np.array(img)
            original_shape = arr.shape

            try:
                import cv2
                # Convert to LAB
                lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(float)

                # Normalize each channel
                for i in range(3):
                    lab[:, :, i] = (lab[:, :, i] - lab[:, :, i].mean()) / (lab[:, :, i].std() + 1e-6)
                    lab[:, :, i] = lab[:, :, i] * self.target_std[i] + self.target_mean[i]

                # Convert back to RGB
                normalized = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
            except ImportError:
                # Fallback: use RGB statistics
                normalized = arr.astype(float).copy()
                for i in range(3):
                    normalized[:, :, i] = (normalized[:, :, i] - normalized[:, :, i].mean()) / (normalized[:, :, i].std() + 1e-6)
                    normalized[:, :, i] = normalized[:, :, i] * self.target_std[i] + self.target_mean[i]
                normalized = np.clip(normalized, 0, 255).astype(np.uint8)

            normalized_img = Image.fromarray(normalized)

            # Validate output
            result.output_valid = self._validate_output(normalized_img, img.size)
            if not result.output_valid:
                result.success = False
                result.fallback_used = True
                result.fallback_reason = "Output validation failed"
                return img, result

            return normalized_img, result

        except Exception as e:
            result.success = False
            result.fallback_used = True
            result.fallback_reason = str(e)
            logger.warning(f"Reinhard normalization failed: {e}, using fallback")
            return img, result


class RawNormalizer(StainNormalizer):
    """No normalization (raw baseline)."""

    def __init__(self) -> None:
        super().__init__()
        self.method = "raw"

    def fit(self, reference_images: List[Image.Image], reference_id: str = "") -> None:
        """No fitting needed for raw baseline."""
        self.reference_id = reference_id

    def transform(self, img: Image.Image) -> Tuple[Image.Image, StainNormalizationResult]:
        """Return image unchanged."""
        result = StainNormalizationResult(method="raw", reference_id=self.reference_id)
        result.output_valid = True
        return img, result


class AugmentationOnlyNormalizer(StainNormalizer):
    """Augmentation-only baseline (no stain normalization)."""

    def __init__(self) -> None:
        super().__init__()
        self.method = "augmentation_only"

    def fit(self, reference_images: List[Image.Image], reference_id: str = "") -> None:
        """No fitting needed for augmentation-only baseline."""
        self.reference_id = reference_id

    def transform(self, img: Image.Image) -> Tuple[Image.Image, StainNormalizationResult]:
        """Return image unchanged (augmentation applied separately)."""
        result = StainNormalizationResult(method="augmentation_only", reference_id=self.reference_id)
        result.output_valid = True
        return img, result


# ─── Stain normalization registry ────────────────────────────────────────────

STAIN_NORMALIZERS = {
    "raw": RawNormalizer,
    "macenko": MacenkoNormalizer,
    "reinhard": ReinhardNormalizer,
    "augmentation_only": AugmentationOnlyNormalizer,
}


def get_stain_normalizer(method: str) -> StainNormalizer:
    """Get stain normalizer by method name."""
    if method not in STAIN_NORMALIZERS:
        raise ValueError(f"Unknown stain normalization method: {method}. Available: {list(STAIN_NORMALIZERS.keys())}")
    return STAIN_NORMALIZERS[method]()
