"""Image validation: safe decode and integrity checks.

Fail-closed: any validation failure rejects the image.
"""
from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple

from PIL import Image

from mem.security.input_validation import InputValidator


@dataclass
class ImageValidationResult:
    """Result of image validation."""
    valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.valid = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


class SafeImageDecoder:
    """Safely decodes images with validation.

    Fail-closed: any decode failure rejects the image.
    """

    # Allowed formats
    ALLOWED_FORMATS = {"PNG", "JPEG", "TIFF", "BMP", "GIF", "WEBP"}

    # Maximum dimensions
    MAX_DIMENSION = 10000
    MAX_PIXELS = 100_000_000  # 100 megapixels

    # Minimum dimensions
    MIN_DIMENSION = 16

    def __init__(self) -> None:
        self.input_validator = InputValidator()

    def decode(self, filepath: Path) -> Tuple[Optional[Image.Image], ImageValidationResult]:
        """Safely decode an image file.

        Args:
            filepath: Path to image file.

        Returns:
            Tuple of (PIL Image or None, validation result).
        """
        result = ImageValidationResult()

        # Check file exists
        if not filepath.exists():
            result.add_error(f"File not found: {filepath}")
            return None, result

        # Check file size
        file_size = filepath.stat().st_size
        if file_size > 100 * 1024 * 1024:  # 100 MB
            result.add_error(f"File too large: {file_size} bytes")
            return None, result

        # Check extension
        if filepath.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif", ".webp"}:
            result.add_error(f"Invalid image extension: {filepath.suffix}")
            return None, result

        # Try to decode
        try:
            with Image.open(filepath) as img:
                # Check format
                if img.format not in self.ALLOWED_FORMATS:
                    result.add_error(f"Invalid image format: {img.format}")
                    return None, result

                # Check dimensions
                width, height = img.size
                if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
                    result.add_error(f"Image dimensions too large: {width}x{height}")
                    return None, result
                if width * height > self.MAX_PIXELS:
                    result.add_error(f"Image pixels too many: {width * height}")
                    return None, result
                if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
                    result.add_error(f"Image too small: {width}x{height}")
                    return None, result

                # Verify image can be loaded
                img.verify()

                # Re-open for actual loading (verify() closes the file)
                img = Image.open(filepath)

                # Check for decompression bomb
                if hasattr(Image, "DecompressionBombError"):
                    try:
                        img.load()
                    except Image.DecompressionBombError:
                        result.add_error("Decompression bomb detected")
                        return None, result

                # Convert to RGB if necessary
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                    result.add_warning(f"Converted image from {img.mode} to RGB")

                result.metadata = {
                    "width": width,
                    "height": height,
                    "format": img.format,
                    "mode": img.mode,
                    "file_size": file_size,
                }

                return img, result

        except Image.DecompressionBombError:
            result.add_error("Decompression bomb detected")
            return None, result
        except Exception as e:
            result.add_error(f"Failed to decode image: {e}")
            return None, result

    def decode_bytes(self, data: bytes) -> Tuple[Optional[Image.Image], ImageValidationResult]:
        """Safely decode an image from bytes.

        Args:
            data: Image bytes.

        Returns:
            Tuple of (PIL Image or None, validation result).
        """
        result = ImageValidationResult()

        # Check size
        if len(data) > 100 * 1024 * 1024:  # 100 MB
            result.add_error(f"Image data too large: {len(data)} bytes")
            return None, result

        # Try to decode
        try:
            img = Image.open(io.BytesIO(data))

            # Check format
            if img.format not in self.ALLOWED_FORMATS:
                result.add_error(f"Invalid image format: {img.format}")
                return None, result

            # Check dimensions
            width, height = img.size
            if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
                result.add_error(f"Image dimensions too large: {width}x{height}")
                return None, result
            if width * height > self.MAX_PIXELS:
                result.add_error(f"Image pixels too many: {width * height}")
                return None, result
            if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
                result.add_error(f"Image too small: {width}x{height}")
                return None, result

            # Verify image can be loaded
            img.verify()

            # Re-open for actual loading
            img = Image.open(io.BytesIO(data))

            # Convert to RGB if necessary
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
                result.add_warning(f"Converted image from {img.mode} to RGB")

            result.metadata = {
                "width": width,
                "height": height,
                "format": img.format,
                "mode": img.mode,
                "file_size": len(data),
            }

            return img, result

        except Exception as e:
            result.add_error(f"Failed to decode image: {e}")
            return None, result

    def compute_hash(self, filepath: Path) -> str:
        """Compute SHA256 hash of an image file."""
        return hashlib.sha256(filepath.read_bytes()).hexdigest()

    def strip_exif(self, img: Image.Image) -> Image.Image:
        """Strip EXIF metadata from an image."""
        # Create a new image without EXIF
        data = list(img.getdata())
        clean_img = Image.new(img.mode, img.size)
        clean_img.putdata(data)
        return clean_img


class ImageValidator:
    """Validates images for research use.

    Fail-closed: any validation failure rejects the image.
    """

    def __init__(self) -> None:
        self.decoder = SafeImageDecoder()

    def validate_file(self, filepath: Path) -> ImageValidationResult:
        """Validate an image file."""
        img, result = self.decoder.decode(filepath)
        if img is None:
            return result

        # Additional validation
        self._validate_content(img, result)

        return result

    def validate_bytes(self, data: bytes) -> ImageValidationResult:
        """Validate image bytes."""
        img, result = self.decoder.decode_bytes(data)
        if img is None:
            return result

        self._validate_content(img, result)

        return result

    def _validate_content(self, img: Image.Image, result: ImageValidationResult) -> None:
        """Validate image content."""
        import numpy as np

        arr = np.array(img)

        # Check for NaN/Inf
        if np.isnan(arr).any():
            result.add_error("Image contains NaN values")
        if np.isinf(arr).any():
            result.add_error("Image contains Inf values")

        # Check for blank image (all same color)
        if arr.std() < 1.0:
            result.add_warning("Image appears blank (very low variance)")

        # Check for extreme brightness
        mean_brightness = arr.mean()
        if mean_brightness < 5:
            result.add_warning("Image is very dark")
        elif mean_brightness > 250:
            result.add_warning("Image is very bright")

    def validate_directory(self, directory: Path) -> Tuple[int, int, List[str]]:
        """Validate all images in a directory.

        Returns:
            Tuple of (valid_count, invalid_count, error_messages).
        """
        valid_count = 0
        invalid_count = 0
        errors = []

        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif", "*.bmp", "*.gif", "*.webp"]:
            for img_path in directory.rglob(ext):
                result = self.validate_file(img_path)
                if result.valid:
                    valid_count += 1
                else:
                    invalid_count += 1
                    errors.append(f"{img_path}: {result.errors}")

        return valid_count, invalid_count, errors
