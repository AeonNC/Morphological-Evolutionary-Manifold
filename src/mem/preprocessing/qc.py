"""Image quality control: blur, brightness, contrast, saturation, etc."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

from PIL import Image


@dataclass
class QCResult:
    """Result of quality control checks."""
    blur_score: Optional[float] = None
    brightness_score: Optional[float] = None
    contrast_score: Optional[float] = None
    saturation_score: Optional[float] = None
    background_fraction: Optional[float] = None
    focus_score: Optional[float] = None
    compression_artifact_proxy: Optional[float] = None
    color_outlier_score: Optional[float] = None
    aspect_ratio: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    passed: bool = True
    flags: List[str] = field(default_factory=list)

    def add_flag(self, flag: str) -> None:
        self.flags.append(flag)


def perform_qc(img_np: np.ndarray) -> QCResult:
    """Convenience function to run QC on a numpy image."""
    qc = ImageQC()
    # Convert numpy array back to PIL Image because compute_all expects one
    from PIL import Image
    img_pil = Image.fromarray(img_np)
    return qc.compute_all(img_pil)


def qc_passed(result: QCResult) -> bool:
    """Module-level convenience wrapper around `ImageQC.qc_passed`."""
    return ImageQC().qc_passed(result)

class ImageQC:
    """Image quality control metrics."""

    def __init__(self) -> None:
        pass

    def compute_all(self, img: Image.Image) -> QCResult:
        """Compute all QC metrics for an image."""
        result = QCResult()

        if not HAS_NUMPY:
            result.add_flag("NUMPY_NOT_AVAILABLE")
            return result

        # Convert to numpy array
        arr = np.array(img)

        # Basic info
        result.height, result.width = arr.shape[:2]
        result.aspect_ratio = result.width / result.height if result.height > 0 else None

        # Blur score (Laplacian variance)
        result.blur_score = self.compute_blur_score(arr)

        # Brightness
        result.brightness_score = self.compute_brightness(arr)

        # Contrast
        result.contrast_score = self.compute_contrast(arr)

        # Saturation
        result.saturation_score = self.compute_saturation(arr)

        # Background fraction
        result.background_fraction = self.compute_background_fraction(arr)

        # Focus score
        result.focus_score = self.compute_focus_score(arr)

        # Compression artifact proxy
        result.compression_artifact_proxy = self.compute_compression_artifact_proxy(arr)

        # Color outlier score
        result.color_outlier_score = self.compute_color_outlier_score(arr)

        # Check thresholds
        self._check_thresholds(result)

        return result

    def compute_blur_score(self, arr: np.ndarray) -> float:
        """Compute blur score using Laplacian variance.

        Higher values indicate sharper images.
        """
        try:
            import cv2
            if len(arr.shape) == 3:
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            else:
                gray = arr
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            return float(laplacian_var)
        except ImportError:
            # Fallback: use gradient magnitude on a single-channel luma
            # image. np.gradient on a multi-channel (H, W, C) array
            # differentiates along every axis including the channel axis
            # and returns one array per axis, so it must be collapsed to
            # grayscale first or the 2-value unpack below raises ValueError.
            gray_arr = self._to_luma(arr)
            gy, gx = np.gradient(gray_arr.astype(float))
            return float(np.sqrt(gx**2 + gy**2).mean())

    @staticmethod
    def _to_luma(arr: np.ndarray) -> np.ndarray:
        """Collapse an (H, W, C) array to a single-channel luma image.

        np.gradient on a multi-channel array differentiates along every
        axis including the channel axis, so no-cv2 fallbacks that use
        np.gradient must operate on a single-channel image.
        """
        if arr.ndim == 3:
            return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        return arr

    def compute_brightness(self, arr: np.ndarray) -> float:
        """Compute mean brightness (0-255)."""
        if len(arr.shape) == 3:
            # Convert to grayscale
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            return float(gray.mean())
        return float(arr.mean())

    def compute_contrast(self, arr: np.ndarray) -> float:
        """Compute contrast (standard deviation)."""
        if len(arr.shape) == 3:
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            return float(gray.std())
        return float(arr.std())

    def compute_saturation(self, arr: np.ndarray) -> float:
        """Compute mean saturation (HSV).

        A grayscale (2D, single-channel) image has no saturation by
        definition -- cv2.cvtColor(..., COLOR_RGB2HSV) requires exactly 3
        channels and raises cv2.error (not ImportError) on anything else,
        so the channel-count check must happen before calling it, not be
        caught alongside the "cv2 not installed" fallback.
        """
        if len(arr.shape) != 3:
            return 0.0
        try:
            import cv2
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            return float(hsv[:, :, 1].mean())
        except ImportError:
            # Fallback: use max - min across channels
            return float((arr.max(axis=2) - arr.min(axis=2)).mean())

    def compute_background_fraction(self, arr: np.ndarray) -> float:
        """Compute fraction of background pixels (near-white)."""
        if len(arr.shape) == 3:
            # Background is near-white
            white_mask = (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
            return float(white_mask.mean())
        return float((arr > 240).mean())

    def compute_focus_score(self, arr: np.ndarray) -> float:
        """Compute focus score (Tenengrad)."""
        try:
            import cv2
            if len(arr.shape) == 3:
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            else:
                gray = arr
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            return float(np.sqrt(sobelx**2 + sobely**2).mean())
        except ImportError:
            gray_arr = self._to_luma(arr)
            gy, gx = np.gradient(gray_arr.astype(float))
            return float(np.sqrt(gx**2 + gy**2).mean())

    def compute_compression_artifact_proxy(self, arr: np.ndarray) -> float:
        """Compute compression artifact proxy (blockiness)."""
        # Measure 8x8 blockiness (JPEG artifact proxy)
        if len(arr.shape) == 3:
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        else:
            gray = arr.astype(float)

        h, w = gray.shape
        block_diffs = []
        for i in range(0, h - 8, 8):
            for j in range(0, w - 8, 8):
                block = gray[i:i+8, j:j+8]
                # Difference at block boundaries
                if j + 8 < w:
                    boundary_diff = np.abs(block[:, -1] - gray[i:i+8, j+8]).mean()
                    block_diffs.append(boundary_diff)

        return float(np.mean(block_diffs)) if block_diffs else 0.0

    def compute_color_outlier_score(self, arr: np.ndarray) -> float:
        """Compute color outlier score (distance from expected color distribution)."""
        if len(arr.shape) != 3:
            return 0.0

        # Expected color distribution for blood smear images
        # (reddish/pinkish tones)
        r, g, b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()

        # Simple heuristic: blood smear images should have R > G > B
        if r > g > b:
            return 0.0
        else:
            return float(abs(r - g) + abs(g - b))

    def _check_thresholds(self, result: QCResult) -> None:
        """Check QC metrics against thresholds."""
        # Size threshold (contract requires a "size" quality summary;
        # mirrors mem.preprocessing.image_validation.SafeImageDecoder.MIN_DIMENSION)
        if result.width is not None and result.height is not None:
            if result.width < 32 or result.height < 32:
                result.add_flag("TOO_SMALL_RESOLUTION")

        # Blur threshold
        if result.blur_score is not None and result.blur_score < 100:
            result.add_flag("LOW_BLUR")

        # Brightness thresholds
        if result.brightness_score is not None:
            if result.brightness_score < 30:
                result.add_flag("VERY_DARK")
            elif result.brightness_score > 220:
                result.add_flag("VERY_BRIGHT")

        # Contrast threshold
        if result.contrast_score is not None and result.contrast_score < 20:
            result.add_flag("LOW_CONTRAST")

        # Background fraction
        if result.background_fraction is not None and result.background_fraction > 0.9:
            result.add_flag("MOSTLY_BACKGROUND")

        # Aspect ratio
        if result.aspect_ratio is not None:
            if result.aspect_ratio < 0.5 or result.aspect_ratio > 2.0:
                result.add_flag("UNUSUAL_ASPECT_RATIO")

    def qc_passed(self, result: QCResult) -> bool:
        """Check if QC passed (no critical flags)."""
        critical_flags = {"VERY_DARK", "VERY_BRIGHT", "MOSTLY_BACKGROUND", "TOO_SMALL_RESOLUTION"}
        return not any(f in critical_flags for f in result.flags)
