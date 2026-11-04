"""TXL-PBC dataset adapter for blood-cell detection.

TXL-PBC is used ONLY for:
- WBC/RBC/platelet localization
- Cell-patch extraction
- Detector robustness

NOT for:
- Leukemia diagnosis
- Blast detection
- MRD
- Genomic inference
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


# TXL-PBC class map
TXL_PBC_CLASS_MAP = {
    0: "WBC",
    1: "RBC",
    2: "Platelet",
}

# Allowed image extensions
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class TXLPBCAdapter:
    """Adapter for TXL-PBC dataset.

    Validates images, labels, and class mappings.
    Creates YOLO-compatible dataset structure.
    """

    def __init__(
        self,
        root_dir: Path,
        class_map: Optional[Dict[int, str]] = None,
        allowed_extensions: Optional[set] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.class_map = class_map or TXL_PBC_CLASS_MAP
        self.allowed_extensions = allowed_extensions or ALLOWED_EXTENSIONS
        self._validation_errors: List[str] = []

    def validate(self) -> Tuple[bool, List[str]]:
        """Validate TXL-PBC dataset structure.

        Returns:
            Tuple of (is_valid, list_of_errors).
        """
        self._validation_errors = []

        if not self.root_dir.exists():
            self._validation_errors.append(f"Root directory not found: {self.root_dir}")
            return False, self._validation_errors

        # Discover images
        images = self._discover_images()
        if not images:
            self._validation_errors.append("No images found in root directory")
            return False, self._validation_errors

        # Validate each image
        for img_path in images:
            self._validate_image(img_path)

        # Discover and validate labels
        labels = self._discover_labels()
        for label_path in labels:
            self._validate_label(label_path, images)

        # Validate class map consistency
        self._validate_class_map()

        return len(self._validation_errors) == 0, self._validation_errors

    def _discover_images(self) -> List[Path]:
        """Discover all image files in root directory."""
        images = []
        for ext in self.allowed_extensions:
            images.extend(self.root_dir.rglob(f"*{ext}"))
            images.extend(self.root_dir.rglob(f"*{ext.upper()}"))
        return sorted(set(images))

    def _discover_labels(self) -> List[Path]:
        """Discover all label files in root directory."""
        labels = list(self.root_dir.rglob("*.txt"))
        return sorted(labels)

    def _validate_image(self, img_path: Path) -> None:
        """Validate a single image file.

        Args:
            img_path: Path to image file.
        """
        # Check extension
        if img_path.suffix.lower() not in self.allowed_extensions:
            self._validation_errors.append(f"Invalid extension: {img_path}")
            return

        # Try to open and verify
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as e:
            self._validation_errors.append(f"Corrupted image {img_path}: {e}")

    def _validate_label(self, label_path: Path, images: List[Path]) -> None:
        """Validate a YOLO label file.

        Args:
            label_path: Path to label file.
            images: List of discovered images.
        """
        # Check corresponding image exists
        img_path = self._find_corresponding_image(label_path, images)
        if img_path is None:
            self._validation_errors.append(f"No corresponding image for label: {label_path}")
            return

        # Validate label format
        try:
            with open(label_path, "r") as f:
                lines = f.readlines()
        except Exception as e:
            self._validation_errors.append(f"Cannot read label {label_path}: {e}")
            return

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                self._validation_errors.append(
                    f"Invalid label format at {label_path}:{line_num} — expected 5 values, got {len(parts)}"
                )
                continue

            try:
                class_id = int(parts[0])
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                self._validation_errors.append(
                    f"Non-numeric values at {label_path}:{line_num}"
                )
                continue

            # Validate class ID
            if class_id not in self.class_map:
                self._validation_errors.append(
                    f"Unknown class_id {class_id} at {label_path}:{line_num}"
                )

            # Validate normalized coordinates
            if not (0 <= cx <= 1 and 0 <= cy <= 1):
                self._validation_errors.append(
                    f"Center coordinates out of [0,1] at {label_path}:{line_num}: ({cx}, {cy})"
                )
            if not (0 < w <= 1 and 0 < h <= 1):
                self._validation_errors.append(
                    f"Width/height out of (0,1] at {label_path}:{line_num}: ({w}, {h})"
                )

    def _find_corresponding_image(self, label_path: Path, images: List[Path]) -> Optional[Path]:
        """Find the image corresponding to a label file.

        Args:
            label_path: Path to label file.
            images: List of discovered images.

        Returns:
            Path to corresponding image, or None.
        """
        stem = label_path.stem
        for img_path in images:
            if img_path.stem == stem:
                return img_path
        return None

    def _validate_class_map(self) -> None:
        """Validate class map consistency."""
        expected_classes = {"WBC", "RBC", "Platelet"}
        actual_classes = set(self.class_map.values())

        if actual_classes != expected_classes:
            self._validation_errors.append(
                f"Class map mismatch: expected {expected_classes}, got {actual_classes}"
            )

    def create_yolo_dataset_yaml(self, output_path: Path, splits: Dict[str, Path]) -> None:
        """Create YOLO-compatible dataset.yaml file.

        Args:
            output_path: Path to write dataset.yaml.
            splits: Dictionary mapping split names to directories.
        """
        yaml_content = {
            "path": str(self.root_dir.resolve()),
            "train": str(splits.get("train", "train")),
            "val": str(splits.get("val", "val")),
            "test": str(splits.get("test", "test")),
            "names": {v: k for k, v in self.class_map.items()},
        }

        # Write as YAML
        import yaml
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(yaml_content, f, default_flow_style=False)

    def get_audit_report(self) -> Dict[str, Any]:
        """Generate data audit report.

        Returns:
            Audit report dictionary.
        """
        images = self._discover_images()
        labels = self._discover_labels()

        return {
            "dataset_name": "TXL-PBC",
            "root_dir": str(self.root_dir),
            "num_images": len(images),
            "num_labels": len(labels),
            "class_map": {str(k): v for k, v in self.class_map.items()},
            "validation_errors": self._validation_errors,
            "is_valid": len(self._validation_errors) == 0,
        }
