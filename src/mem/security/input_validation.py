"""Input Validator: safe input handling for files and metadata.

Fail-closed: any validation failure rejects the input.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple


@dataclass
class ValidationResult:
    """Result of input validation."""
    valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.valid = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


# Allowed image extensions
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif", ".webp"}

# Maximum file size (100 MB)
MAX_FILE_SIZE = 100 * 1024 * 1024

# Maximum image dimensions
MAX_IMAGE_DIMENSION = 10000
MAX_IMAGE_PIXELS = 100_000_000  # 100 megapixels

# Maximum archive extraction size
MAX_ARCHIVE_SIZE = 1024 * 1024 * 1024  # 1 GB

# Dangerous path patterns
PATH_TRAVERSAL_PATTERNS = [
    r"\.\.",
    r"~",
    r"^\s*/",
    r"\\",
    r"\x00",
]

# Dangerous command patterns
COMMAND_INJECTION_PATTERNS = [
    r";\s*rm\s",
    r";\s*del\s",
    r"\|\s*sh",
    r"\|\s*bash",
    r"`[^`]*`",
    r"\$\([^)]*\)",
]


class InputValidator:
    """Validates input files and metadata.

    Fail-closed: any validation failure rejects the input.
    """

    def validate_image_file(self, filepath: Path) -> ValidationResult:
        """Validate an image file."""
        result = ValidationResult()

        # Check file exists
        if not filepath.exists():
            result.add_error(f"File not found: {filepath}")
            return result

        # Check extension
        if filepath.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            result.add_error(f"Invalid image extension: {filepath.suffix}")
            return result

        # Check file size
        file_size = filepath.stat().st_size
        if file_size > MAX_FILE_SIZE:
            result.add_error(f"File too large: {file_size} bytes (max {MAX_FILE_SIZE})")
            return result

        # Check file is readable as image
        try:
            from PIL import Image
            with Image.open(filepath) as img:
                width, height = img.size
                if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                    result.add_error(f"Image dimensions too large: {width}x{height}")
                    return result
                if width * height > MAX_IMAGE_PIXELS:
                    result.add_error(f"Image pixels too many: {width * height}")
                    return result
                # Verify image can be loaded
                img.verify()
        except Exception as e:
            result.add_error(f"Invalid image file: {e}")
            return result

        result.metadata = {
            "width": width,
            "height": height,
            "format": img.format,
            "mode": img.mode,
            "file_size": file_size,
        }
        return result

    def validate_path(self, path: str, base_dir: Optional[Path] = None) -> ValidationResult:
        """Validate a file path for traversal attacks."""
        result = ValidationResult()

        # Check for null bytes
        if "\x00" in path:
            result.add_error("Path contains null bytes")
            return result

        # Check for path traversal patterns
        for pattern in PATH_TRAVERSAL_PATTERNS:
            if re.search(pattern, path):
                result.add_error(f"Path contains dangerous pattern: {pattern}")
                return result

        # Resolve path and check it's within base_dir
        if base_dir is not None:
            try:
                resolved = (base_dir / path).resolve()
                if not str(resolved).startswith(str(base_dir.resolve())):
                    result.add_error(f"Path escapes base directory: {path}")
                    return result
            except Exception as e:
                result.add_error(f"Path resolution failed: {e}")
                return result

        return result

    def validate_metadata_string(self, value: str) -> ValidationResult:
        """Validate a metadata string for injection attacks."""
        result = ValidationResult()

        # Check for command injection patterns
        for pattern in COMMAND_INJECTION_PATTERNS:
            if re.search(pattern, value):
                result.add_error(f"Metadata contains dangerous pattern: {pattern}")
                return result

        # Check for excessive length
        if len(value) > 10000:
            result.add_error("Metadata string too long")
            return result

        return result

    def validate_archive(self, archive_path: Path, extract_dir: Path) -> ValidationResult:
        """Validate an archive before extraction."""
        result = ValidationResult()

        if not archive_path.exists():
            result.add_error(f"Archive not found: {archive_path}")
            return result

        # Check archive size
        archive_size = archive_path.stat().st_size
        if archive_size > MAX_ARCHIVE_SIZE:
            result.add_error(f"Archive too large: {archive_size} bytes")
            return result

        # Validate archive contents
        import zipfile
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                total_size = 0
                for info in zf.infolist():
                    # Check for path traversal in archive
                    if info.filename.startswith("/") or ".." in info.filename:
                        result.add_error(f"Archive contains path traversal: {info.filename}")
                        return result
                    total_size += info.file_size
                    if total_size > MAX_ARCHIVE_SIZE:
                        result.add_error(f"Archive extraction too large: {total_size} bytes")
                        return result
        except Exception as e:
            result.add_error(f"Invalid archive: {e}")
            return result

        return result

    def compute_file_hash(self, filepath: Path) -> str:
        """Compute SHA256 hash of a file."""
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def validate_image_array(self, array, expected_channels: Optional[Set[int]] = None) -> ValidationResult:
        """Validate a numpy image array."""
        result = ValidationResult()

        import numpy as np

        # Check for NaN/Inf
        if np.isnan(array).any():
            result.add_error("Image array contains NaN values")
        if np.isinf(array).any():
            result.add_error("Image array contains Inf values")

        # Check dimensions
        if array.ndim not in (2, 3):
            result.add_error(f"Invalid image dimensions: {array.ndim}")
            return result

        # Check channels
        if array.ndim == 3:
            channels = array.shape[2]
            if expected_channels and channels not in expected_channels:
                result.add_error(f"Unexpected channel count: {channels}")

        # Check size
        if array.shape[0] < 16 or array.shape[1] < 16:
            result.add_error(f"Image too small: {array.shape}")
        if array.shape[0] > MAX_IMAGE_DIMENSION or array.shape[1] > MAX_IMAGE_DIMENSION:
            result.add_error(f"Image too large: {array.shape}")

        return result
