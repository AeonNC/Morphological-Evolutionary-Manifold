"""Dataset interfaces for direct-cell and extracted-patch records.

Supports synthetic data and future real manifest rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from mem.data.synthetic import generate_synthetic_dataset, assign_splits


class SyntheticCellDataset(Dataset):
    """Synthetic dataset for CPU smoke testing.

    Creates deterministic synthetic images and labels that do NOT resemble
    or claim to be real medical data.
    """

    def __init__(
        self,
        num_samples: int = 100,
        num_classes: int = 5,
        image_size: int = 64,
        seed: int = 42,
        split: str = "train",
        missing_label_ratio: float = 0.1,
    ) -> None:
        """Initialize synthetic dataset.

        Args:
            num_samples: Number of samples.
            num_classes: Number of classes.
            image_size: Image size.
            seed: Random seed.
            split: Split to filter ("train", "val", "test").
            missing_label_ratio: Ratio of missing labels.
        """
        self.split = split
        self.records = generate_synthetic_dataset(
            num_samples=num_samples,
            num_classes=num_classes,
            image_size=image_size,
            seed=seed,
            missing_label_ratio=missing_label_ratio,
        )
        # Assign splits
        self.records = assign_splits(self.records, seed=seed)
        # Filter by split
        self.records = [r for r in self.records if r["split"] == split]

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample by index.

        Args:
            idx: Sample index.

        Returns:
            Sample dictionary with image, labels, and metadata.
        """
        record = self.records[idx]

        # Convert PIL Image to tensor
        img = record["image"]
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        return {
            "image": img_tensor,
            "record_id": record["record_id"],
            "parent_image_id": record.get("parent_image_id"),
            "patient_id": record.get("patient_id"),
            "subject_id": record.get("subject_id"),
            "slide_id": record.get("slide_id"),
            "split": record["split"],
            "dataset_name": record["dataset_name"],
            "labels": record["labels"],
        }


class ManifestCellDataset(Dataset):
    """Dataset backed by a manifest file.

    For future use with real data.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str = "train",
        transform: Optional[Any] = None,
    ) -> None:
        """Initialize manifest-backed dataset.

        Args:
            manifest_path: Path to manifest file.
            split: Split to filter.
            transform: Optional transform.
        """
        import pandas as pd

        self.split = split
        self.transform = transform
        self.df = pd.read_parquet(manifest_path)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample by index.

        Args:
            idx: Sample index.

        Returns:
            Sample dictionary.
        """
        row = self.df.iloc[idx]

        # Load image
        img_path = Path(row["image_path"])
        img = Image.open(img_path).convert("RGB")
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        if self.transform:
            img_tensor = self.transform(img_tensor)

        # Extract labels
        labels = {}
        if "morphology_label" in row:
            labels["morphology"] = int(row["morphology_label"]) if pd.notna(row["morphology_label"]) else -1
        if "disease_label" in row:
            labels["disease"] = int(row["disease_label"]) if pd.notna(row["disease_label"]) else -1

        return {
            "image": img_tensor,
            "record_id": row.get("record_id", f"record_{idx}"),
            "parent_image_id": row.get("parent_image_id"),
            "patient_id": row.get("patient_id"),
            "subject_id": row.get("subject_id"),
            "slide_id": row.get("slide_id"),
            "split": row["split"],
            "dataset_name": row.get("dataset_name", "unknown"),
            "labels": labels,
        }


import numpy as np
import pandas as pd
