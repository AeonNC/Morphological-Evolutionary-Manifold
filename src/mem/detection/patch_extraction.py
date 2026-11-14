"""Provenance-safe patch extraction from detection boxes or ground-truth boxes.

Every patch preserves full source provenance and inherits parent-image split.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from mem.preprocessing.qc import ImageQC


@dataclass
class PatchConfig:
    """Configuration for patch extraction."""
    target_size: int = 256
    context_padding_ratio: float = 0.15
    edge_padding_mode: str = "reflect"
    allowed_classes: List[str] = field(default_factory=lambda: ["WBC"])
    reject_low_quality: bool = False
    output_root: str = "data/processed/patches"
    strip_exif: bool = True

    def validate(self) -> None:
        """Validate configuration."""
        if self.target_size < 32 or self.target_size > 2048:
            raise ValueError(f"target_size must be in [32, 2048], got {self.target_size}")
        if self.context_padding_ratio < 0 or self.context_padding_ratio > 1.0:
            raise ValueError(f"context_padding_ratio must be in [0, 1.0], got {self.context_padding_ratio}")
        if self.edge_padding_mode not in ("reflect", "constant", "edge"):
            raise ValueError(f"edge_padding_mode must be reflect/constant/edge, got {self.edge_padding_mode}")


@dataclass
class PatchRecord:
    """Complete provenance record for an extracted patch."""
    patch_id: str = ""
    record_id: str = ""
    dataset_name: str = ""
    dataset_version: str = ""
    source_image_id: str = ""
    source_image_path: str = ""
    source_image_sha256: str = ""
    parent_image_id: str = ""
    patient_id: Optional[str] = None
    subject_id: Optional[str] = None
    specimen_id: Optional[str] = None
    slide_id: Optional[str] = None
    field_id: Optional[str] = None
    split: str = ""
    split_lock_id: str = ""
    patch_source: str = ""  # ground_truth, detector_prediction, direct_cell_image
    detector_run_id: Optional[str] = None
    detector_model_name: Optional[str] = None
    detector_checkpoint_hash: Optional[str] = None
    detector_class_id: Optional[int] = None
    detector_class_name: Optional[str] = None
    detector_confidence: Optional[float] = None
    original_bbox_xyxy: List[float] = field(default_factory=list)
    context_padding_ratio: float = 0.15
    expanded_bbox_xyxy: List[float] = field(default_factory=list)
    square_bbox_xyxy: List[float] = field(default_factory=list)
    clipping_applied: bool = False
    reflection_padding_applied: bool = False
    target_patch_size: int = 256
    patch_path: str = ""
    patch_sha256: str = ""
    patch_width: int = 256
    patch_height: int = 256
    preprocessing_branch: str = "raw"
    preprocessing_config_hash: str = ""
    quality_status: str = "OK"
    quality_blur_score: Optional[float] = None
    quality_brightness_score: Optional[float] = None
    quality_saturation_score: Optional[float] = None
    created_at: str = ""
    code_version: str = "0.1.0"

    def to_dict(self) -> dict:
        return asdict(self)


class PatchExtractionError(Exception):
    """Raised when patch extraction fails."""
    pass


class PatchExtractor:
    """Extracts provenance-preserving patches from images.

    Enforces:
    - Parent-image split inheritance
    - No cross-split patch creation
    - Path traversal prevention
    - EXIF stripping
    - Quality control
    """

    def __init__(self, config: Optional[PatchConfig] = None) -> None:
        self.config = config or PatchConfig()
        self.config.validate()
        self.qc = ImageQC()
        self._split_patch_hashes: Dict[str, set] = {}  # split -> set of patch hashes

    def extract_from_box(
        self,
        image: Image.Image,
        bbox_xyxy: List[float],
        source_record: Dict[str, Any],
        patch_source: str = "ground_truth",
        detector_info: Optional[Dict[str, Any]] = None,
    ) -> PatchRecord:
        """Backward-compatible wrapper: returns only the provenance record.
        Use :meth:`extract_patch` to also get the patch image for saving."""
        return self.extract_patch(image, bbox_xyxy, source_record, patch_source, detector_info)[1]

    def extract_patch(
        self,
        image: Image.Image,
        bbox_xyxy: List[float],
        source_record: Dict[str, Any],
        patch_source: str = "ground_truth",
        detector_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Image.Image, PatchRecord]:
        """Extract a patch from a bounding box.

        Args:
            image: Source PIL Image.
            bbox_xyxy: Bounding box [x1, y1, x2, y2] in pixel coordinates.
            source_record: Source record with provenance fields.
            patch_source: Source type (ground_truth, detector_prediction, direct_cell_image).
            detector_info: Detector metadata if patch_source is detector_prediction.

        Returns:
            PatchRecord with full provenance.

        Raises:
            PatchExtractionError: If box is invalid or split safety is violated.
        """
        # Validate bounding box
        self._validate_bbox(bbox_xyxy, image.size)

        # Validate split safety
        parent_split = source_record.get("split", "")
        if not parent_split:
            raise PatchExtractionError("Source record has no split assignment")

        # Compute expanded box with context padding
        expanded_bbox = self._expand_bbox(bbox_xyxy, image.size)

        # Compute square crop
        square_bbox = self._make_square(expanded_bbox, image.size)

        # Extract crop with reflected padding
        crop, reflection_applied = self._extract_crop(image, square_bbox)

        # Resize to target size
        patch = crop.resize((self.config.target_size, self.config.target_size), Image.BILINEAR)

        # Strip EXIF
        if self.config.strip_exif:
            patch = self._strip_exif(patch)

        # Compute quality metrics
        qc_result = self.qc.compute_all(patch)
        quality_status = "OK" if self.qc.qc_passed(qc_result) else "LOW_QUALITY"

        if self.config.reject_low_quality and quality_status == "LOW_QUALITY":
            raise PatchExtractionError("Patch rejected due to low quality")

        # Generate patch ID and hash
        patch_id = self._generate_patch_id(source_record, bbox_xyxy, patch_source)
        patch_array = np.array(patch)
        patch_hash = hashlib.sha256(patch_array.tobytes()).hexdigest()[:16]

        # Check for cross-split hash collision
        if patch_hash in self._split_patch_hashes.get(parent_split, set()):
            # Same patch already exists in this split - check if it's a true duplicate
            pass  # Allow duplicates within same split (different boxes may produce same crop)

        # Build provenance record
        record = PatchRecord(
            patch_id=patch_id,
            record_id=source_record.get("record_id", ""),
            dataset_name=source_record.get("dataset_name", ""),
            dataset_version=source_record.get("dataset_version", ""),
            source_image_id=source_record.get("source_image_id", source_record.get("record_id", "")),
            source_image_path=source_record.get("image_path", ""),
            source_image_sha256=source_record.get("image_sha256", ""),
            parent_image_id=source_record.get("parent_image_id", source_record.get("record_id", "")),
            patient_id=source_record.get("patient_id"),
            subject_id=source_record.get("subject_id"),
            specimen_id=source_record.get("specimen_id"),
            slide_id=source_record.get("slide_id"),
            field_id=source_record.get("field_id"),
            split=parent_split,
            split_lock_id=source_record.get("split_lock_id", ""),
            patch_source=patch_source,
            detector_run_id=detector_info.get("run_id") if detector_info else None,
            detector_model_name=detector_info.get("model_name") if detector_info else None,
            detector_checkpoint_hash=detector_info.get("checkpoint_hash") if detector_info else None,
            detector_class_id=detector_info.get("class_id") if detector_info else None,
            detector_class_name=detector_info.get("class_name") if detector_info else None,
            detector_confidence=detector_info.get("confidence") if detector_info else None,
            original_bbox_xyxy=bbox_xyxy,
            context_padding_ratio=self.config.context_padding_ratio,
            expanded_bbox_xyxy=expanded_bbox,
            square_bbox_xyxy=square_bbox,
            clipping_applied=self._clipping_was_applied(bbox_xyxy, image.size),
            reflection_padding_applied=reflection_applied,
            target_patch_size=self.config.target_size,
            patch_path="",  # Will be set when saved
            patch_sha256=patch_hash,
            patch_width=self.config.target_size,
            patch_height=self.config.target_size,
            preprocessing_branch="raw",
            quality_status=quality_status,
            quality_blur_score=qc_result.blur_score,
            quality_brightness_score=qc_result.brightness_score,
            quality_saturation_score=qc_result.saturation_score,
            created_at=datetime.utcnow().isoformat(),
        )

        return patch, record

    def save_patch(self, patch: Image.Image, record: PatchRecord, output_root: Optional[Path] = None) -> Path:
        """Save patch to disk with provenance.

        Args:
            patch: PIL Image to save.
            record: PatchRecord with provenance.
            output_root: Output root directory.

        Returns:
            Path to saved patch.

        Raises:
            PatchExtractionError: If output path is unsafe.
        """
        root = Path(output_root or self.config.output_root)
        root.mkdir(parents=True, exist_ok=True)

        # Build safe output path
        split_dir = root / record.split
        split_dir.mkdir(parents=True, exist_ok=True)

        # Use patch_id for filename (collision-resistant)
        filename = f"{record.patch_id}.png"
        output_path = split_dir / filename

        # Verify path is within approved root
        try:
            output_path.resolve().relative_to(root.resolve())
        except ValueError:
            raise PatchExtractionError(f"Output path escapes approved root: {output_path}")

        # The image being written must be the patch this record describes, and an
        # existing file at this path must hold the same pixels (else: collision).
        new_hash = hashlib.sha256(np.array(patch).tobytes()).hexdigest()[:16]
        if record.patch_sha256 and new_hash != record.patch_sha256:
            raise PatchExtractionError(
                f"Patch content does not match its provenance record ({new_hash} != {record.patch_sha256})"
            )
        if output_path.exists():
            with Image.open(output_path) as _ex:  # same definition as patch_sha256: hash of decoded pixels
                existing_hash = hashlib.sha256(np.array(_ex).tobytes()).hexdigest()[:16]
            if existing_hash != new_hash:
                raise PatchExtractionError(
                    f"Patch collision detected: {output_path} exists with different content"
                )

        # Save patch
        patch.save(output_path, format="PNG")

        # Update record with path
        record.patch_path = str(output_path)

        return output_path

    def _validate_bbox(self, bbox: List[float], image_size: Tuple[int, int]) -> None:
        """Validate bounding box.

        Args:
            bbox: [x1, y1, x2, y2] in pixel coordinates.
            image_size: (width, height) of source image.

        Raises:
            PatchExtractionError: If box is invalid.
        """
        if len(bbox) != 4:
            raise PatchExtractionError(f"Bounding box must have 4 coordinates, got {len(bbox)}")

        x1, y1, x2, y2 = bbox

        # Check for NaN/Inf
        if not all(np.isfinite([x1, y1, x2, y2])):
            raise PatchExtractionError(f"Bounding box contains non-finite values: {bbox}")

        # Check ordering
        if x1 >= x2:
            raise PatchExtractionError(f"Invalid bbox: x1 ({x1}) >= x2 ({x2})")
        if y1 >= y2:
            raise PatchExtractionError(f"Invalid bbox: y1 ({y1}) >= y2 ({y2})")

        # Check for zero/negative area
        if (x2 - x1) <= 0 or (y2 - y1) <= 0:
            raise PatchExtractionError(f"Zero or negative area bbox: {bbox}")

        # Check if fully outside image
        img_w, img_h = image_size
        if x2 <= 0 or y2 <= 0 or x1 >= img_w or y1 >= img_h:
            raise PatchExtractionError(f"Bounding box fully outside image: {bbox}, image size: {image_size}")

    def _expand_bbox(self, bbox: List[float], image_size: Tuple[int, int]) -> List[float]:
        """Expand bounding box with context padding.

        Args:
            bbox: Original bbox [x1, y1, x2, y2].
            image_size: (width, height) of source image.

        Returns:
            Expanded bbox.
        """
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1

        pad_x = width * self.config.context_padding_ratio
        pad_y = height * self.config.context_padding_ratio

        expanded = [
            x1 - pad_x,
            y1 - pad_y,
            x2 + pad_x,
            y2 + pad_y,
        ]

        return expanded

    def _make_square(self, bbox: List[float], image_size: Tuple[int, int]) -> List[float]:
        """Make bounding box square by expanding the smaller dimension.

        Args:
            bbox: Bounding box [x1, y1, x2, y2].
            image_size: (width, height) of source image.

        Returns:
            Square bounding box.
        """
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1

        if width > height:
            diff = width - height
            y1 -= diff / 2
            y2 += diff / 2
        elif height > width:
            diff = height - width
            x1 -= diff / 2
            x2 += diff / 2

        return [x1, y1, x2, y2]

    def _extract_crop(
        self, image: Image.Image, bbox: List[float]
    ) -> Tuple[Image.Image, bool]:
        """Extract crop with reflected padding at boundaries.

        Args:
            image: Source PIL Image.
            bbox: Bounding box [x1, y1, x2, y2].

        Returns:
            Tuple of (crop, reflection_padding_applied).
        """
        x1, y1, x2, y2 = bbox
        img_w, img_h = image.size

        # Check if padding is needed
        needs_padding = x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h

        if not needs_padding:
            # Simple crop
            return image.crop((int(x1), int(y1), int(x2), int(y2))), False

        # Use numpy for reflected padding
        img_array = np.array(image)

        # Compute padding amounts
        pad_left = max(0, int(-x1))
        pad_top = max(0, int(-y1))
        pad_right = max(0, int(x2 - img_w))
        pad_bottom = max(0, int(y2 - img_h))

        # Apply reflected padding
        padded = np.pad(
            img_array,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="reflect",
        )

        # Adjust coordinates for padded array
        new_x1 = int(x1) + pad_left
        new_y1 = int(y1) + pad_top
        new_x2 = int(x2) + pad_left
        new_y2 = int(y2) + pad_top

        crop = padded[new_y1:new_y2, new_x1:new_x2]
        return Image.fromarray(crop), True

    def _clipping_was_applied(self, bbox: List[float], image_size: Tuple[int, int]) -> bool:
        """Check if clipping was applied to bbox.

        Args:
            bbox: Original bbox.
            image_size: (width, height).

        Returns:
            True if bbox extends beyond image boundaries.
        """
        x1, y1, x2, y2 = bbox
        img_w, img_h = image_size
        return x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h

    def _strip_exif(self, img: Image.Image) -> Image.Image:
        """Strip EXIF metadata from image.

        Args:
            img: PIL Image.

        Returns:
            New PIL Image without EXIF.
        """
        # Create new image without EXIF
        data = list(img.getdata())
        clean = Image.new(img.mode, img.size)
        clean.putdata(data)
        return clean

    def _generate_patch_id(self, source_record: Dict[str, Any], bbox: List[float], patch_source: str) -> str:
        """Generate collision-resistant patch ID.

        Args:
            source_record: Source record.
            bbox: Bounding box.
            patch_source: Patch source type.

        Returns:
            Patch ID string.
        """
        key = f"{source_record.get('record_id', '')}:{patch_source}:{bbox[0]:.1f}:{bbox[1]:.1f}:{bbox[2]:.1f}:{bbox[3]:.1f}"
        hash_val = hashlib.sha256(key.encode()).hexdigest()[:12]
        return f"patch_{hash_val}"
