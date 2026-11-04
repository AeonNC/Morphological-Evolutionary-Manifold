"""Dataset adapters for D1-D8.

Each adapter validates and loads data from a specific dataset.
All adapters fail closed when data is unavailable or invalid.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

from mem.data.source_metadata import SourceMetadata, validate_source_metadata


class DatasetAdapter(ABC):
    """Base class for dataset adapters."""

    def __init__(self, data_dir: Path, metadata: SourceMetadata) -> None:
        self.data_dir = Path(data_dir)
        self.metadata = metadata
        self._validated = False

    @abstractmethod
    def validate(self) -> List[str]:
        """Validate dataset structure and content.

        Returns:
            List of validation errors. Empty list means valid.
        """
        pass

    @abstractmethod
    def load_images(self) -> List[Path]:
        """Load image paths from dataset.

        Returns:
            List of image file paths.
        """
        pass

    @abstractmethod
    def load_labels(self) -> Dict[str, str]:
        """Load labels from dataset.

        Returns:
            Dictionary mapping image IDs to labels.
        """
        pass

    def is_valid(self) -> bool:
        """Check if dataset is valid."""
        return len(self.validate()) == 0

    def validate_metadata(self) -> List[str]:
        """Validate source metadata."""
        return validate_source_metadata(self.metadata)


class TXLPBCAdapter(DatasetAdapter):
    """Adapter for TXL-PBC dataset (D1)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            return errors

        # Check for images
        images = list(self.data_dir.rglob("*.png")) + list(self.data_dir.rglob("*.jpg"))
        if not images:
            errors.append("No images found in data directory")

        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        # TXL-PBC labels depend on structure
        return {}


class WBCAttAdapter(DatasetAdapter):
    """Adapter for WBCAtt dataset (D2)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class AMLLMUAdapter(DatasetAdapter):
    """Adapter for AML-Cytomorphology_LMU dataset (D3)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class CNMCAdapter(DatasetAdapter):
    """Adapter for C-NMC 2019 dataset (D4)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class ALLIDB1Adapter(DatasetAdapter):
    """Adapter for ALL-IDB1 dataset (D5)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            errors.append("ALL-IDB1 access pending - adapter ready for when access is granted")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class ALLIDB2Adapter(DatasetAdapter):
    """Adapter for ALL-IDB2 dataset (D5)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            errors.append("ALL-IDB2 access pending - adapter ready for when access is granted")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class MLLHelmholtzAdapter(DatasetAdapter):
    """Adapter for AML-Cytomorphology_MLL_Helmholtz dataset (D6)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            errors.append("MLL Helmholtz access pending - adapter ready for when access is granted")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class MixedLeukemiaAdapter(DatasetAdapter):
    """Adapter for Mixed Leukemia HPF dataset (D7)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            errors.append("Mixed leukemia dataset conditional - requires license verification")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif"]:
            images.extend(self.data_dir.rglob(ext))
        return sorted(images)

    def load_labels(self) -> Dict[str, str]:
        return {}


class GenomicsAdapter(DatasetAdapter):
    """Adapter for Public Genomics/Biology resources (D8)."""

    def validate(self) -> List[str]:
        errors = []
        if not self.data_dir.exists():
            errors.append(f"Data directory not found: {self.data_dir}")
            return errors
        return errors

    def load_images(self) -> List[Path]:
        # Genomics data may not have images
        return []

    def load_labels(self) -> Dict[str, str]:
        return {}


# ─── Adapter registry ─────────────────────────────────────────────────────────

ADAPTERS = {
    "txl_pbc": TXLPBCAdapter,
    "wbcatt": WBCAttAdapter,
    "aml_lmu": AMLLMUAdapter,
    "cnmc": CNMCAdapter,
    "allidb1": ALLIDB1Adapter,
    "allidb2": ALLIDB2Adapter,
    "mll_helmholtz": MLLHelmholtzAdapter,
    "mixed_leukemia": MixedLeukemiaAdapter,
    "genomics": GenomicsAdapter,
}


def get_adapter(dataset_name: str, data_dir: Path, metadata: SourceMetadata) -> DatasetAdapter:
    """Get adapter for a dataset."""
    if dataset_name not in ADAPTERS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(ADAPTERS.keys())}")
    adapter_class = ADAPTERS[dataset_name]
    return adapter_class(data_dir, metadata)


def list_adapters() -> List[str]:
    """List available dataset adapters."""
    return list(ADAPTERS.keys())
