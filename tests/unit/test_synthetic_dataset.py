"""Unit tests for synthetic dataset."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.data.datasets import SyntheticCellDataset
from mem.data.synthetic import generate_synthetic_dataset, assign_splits


class TestSyntheticDataset:
    """Test synthetic dataset functionality."""

    def test_dataset_creation(self):
        """Test dataset creation."""
        dataset = SyntheticCellDataset(num_samples=50, num_classes=5, image_size=64, seed=42)
        assert len(dataset) > 0

    def test_dataset_deterministic(self):
        """Test dataset is deterministic with same seed."""
        dataset1 = SyntheticCellDataset(num_samples=50, seed=42)
        dataset2 = SyntheticCellDataset(num_samples=50, seed=42)

        sample1 = dataset1[0]
        sample2 = dataset2[0]

        assert sample1["record_id"] == sample2["record_id"]
        assert torch.equal(sample1["image"], sample2["image"])

    def test_dataset_split_filtering(self):
        """Test dataset filters by split."""
        train_dataset = SyntheticCellDataset(num_samples=100, split="train", seed=42)
        val_dataset = SyntheticCellDataset(num_samples=100, split="val", seed=42)
        test_dataset = SyntheticCellDataset(num_samples=100, split="test", seed=42)

        # All samples should have correct split
        for i in range(len(train_dataset)):
            assert train_dataset[i]["split"] == "train"
        for i in range(len(val_dataset)):
            assert val_dataset[i]["split"] == "val"
        for i in range(len(test_dataset)):
            assert test_dataset[i]["split"] == "test"

    def test_missing_labels(self):
        """Test missing labels are represented as -1."""
        dataset = SyntheticCellDataset(
            num_samples=100, missing_label_ratio=0.5, seed=42
        )
        # Check that some labels are missing
        has_missing = False
        for i in range(len(dataset)):
            sample = dataset[i]
            if sample["labels"]["morphology"] == -1:
                has_missing = True
                break
        assert has_missing

    def test_image_tensor_shape(self):
        """Test image tensor has correct shape."""
        dataset = SyntheticCellDataset(num_samples=10, image_size=64, seed=42)
        sample = dataset[0]
        assert sample["image"].shape == (3, 64, 64)

    def test_assign_splits_group_aware(self):
        """Test split assignment is group-aware."""
        records = generate_synthetic_dataset(num_samples=100, num_groups=10, seed=42)
        records = assign_splits(records, seed=42)

        # Check no group crosses splits
        from collections import defaultdict
        group_splits = defaultdict(set)
        for r in records:
            group_splits[r["parent_image_id"]].add(r["split"])

        for group_id, splits in group_splits.items():
            assert len(splits) == 1, f"Group {group_id} crosses splits: {splits}"
