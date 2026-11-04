"""Balanced and group-aware samplers for training.

All samplers operate ONLY on training data. No validation/test records
can enter the training loader.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterator, List, Optional

import torch
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler):
    """Batch sampler that ensures class balance within each batch.

    Operates only on training data.
    """

    def __init__(
        self,
        labels: List[int],
        batch_size: int,
        num_batches: int,
        seed: int = 42,
    ) -> None:
        """Initialize balanced batch sampler.

        Args:
            labels: List of class labels (missing labels = -1 are excluded).
            batch_size: Batch size.
            num_batches: Number of batches to generate.
            seed: Random seed.
        """
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.seed = seed
        self.epoch = 0

        # Group indices by class (exclude missing labels)
        self.class_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            if label >= 0:  # Exclude missing labels
                self.class_to_indices[label].append(idx)

        self.classes = sorted(self.class_to_indices.keys())
        if not self.classes:
            raise ValueError("No valid labels for balanced sampling")

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic sampling."""
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        """Iterate over batches."""
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        for _ in range(self.num_batches):
            batch = []
            # Sample equally from each class
            samples_per_class = max(1, self.batch_size // len(self.classes))

            for cls in self.classes:
                indices = self.class_to_indices[cls]
                if len(indices) == 0:
                    continue
                # Sample with replacement if needed
                sampled = torch.randint(
                    0, len(indices), (samples_per_class,), generator=g
                ).tolist()
                batch.extend([indices[i] for i in sampled])

            # Trim to batch size
            batch = batch[: self.batch_size]
            yield batch

    def __len__(self) -> int:
        """Number of batches."""
        return self.num_batches


class GroupAwareBatchSampler(Sampler):
    """Batch sampler that keeps groups together.

    Ensures all samples from the same group (patient/subject/slide) are in
    the same batch. Operates only on training data.
    """

    def __init__(
        self,
        group_ids: List[str],
        batch_size: int,
        seed: int = 42,
    ) -> None:
        """Initialize group-aware batch sampler.

        Args:
            group_ids: List of group IDs for each sample.
            batch_size: Batch size.
            seed: Random seed.
        """
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        # Group indices by group ID
        self.group_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, group_id in enumerate(group_ids):
            self.group_to_indices[group_id].append(idx)

        self.groups = list(self.group_to_indices.keys())

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic sampling."""
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        """Iterate over batches."""
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # Shuffle groups
        perm = torch.randperm(len(self.groups), generator=g).tolist()

        batch = []
        for group_idx in perm:
            group = self.groups[group_idx]
            indices = self.group_to_indices[group]

            # Add all indices from this group
            if len(batch) + len(indices) <= self.batch_size:
                batch.extend(indices)
            else:
                # Yield current batch and start new one
                if batch:
                    yield batch
                batch = indices[:]

        if batch:
            yield batch

    def __len__(self) -> int:
        """Approximate number of batches."""
        total = sum(len(indices) for indices in self.group_to_indices.values())
        return (total + self.batch_size - 1) // self.batch_size


def verify_train_only_indices(
    indices: List[int],
    splits: List[str],
    expected_split: str = "train",
) -> bool:
    """Verify that all indices belong to the expected split.

    Args:
        indices: List of sample indices.
        splits: List of split assignments for all samples.
        expected_split: Expected split name.

    Returns:
        True if all indices belong to expected split.

    Raises:
        ValueError: If any index belongs to a different split.
    """
    for idx in indices:
        if splits[idx] != expected_split:
            raise ValueError(
                f"Sample {idx} belongs to split '{splits[idx]}', "
                f"but expected '{expected_split}'. Training sampler must not access validation/test data."
            )
    return True
