"""Synthetic data generator for CPU smoke testing.

Creates deterministic synthetic images and labels that do NOT resemble
or claim to be real medical data.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def generate_synthetic_image(
    size: int = 64,
    seed: int = 42,
    pattern: str = "random",
) -> Image.Image:
    """Generate a synthetic image for testing.

    Args:
        size: Image size (square).
        seed: Random seed.
        pattern: Pattern type ("random", "gradient", "checkerboard").

    Returns:
        PIL Image.
    """
    rng = np.random.default_rng(seed)

    if pattern == "random":
        arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    elif pattern == "gradient":
        x = np.linspace(0, 255, size)
        y = np.linspace(0, 255, size)
        xx, yy = np.meshgrid(x, y)
        arr = np.stack([xx, yy, (xx + yy) / 2], axis=-1).astype(np.uint8)
    elif pattern == "checkerboard":
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        block = size // 4
        for i in range(0, size, block):
            for j in range(0, size, block):
                if (i // block + j // block) % 2 == 0:
                    arr[i:i+block, j:j+block] = 200
                else:
                    arr[i:i+block, j:j+block] = 50
    else:
        arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)

    return Image.fromarray(arr)


def generate_synthetic_dataset(
    num_samples: int = 100,
    num_classes: int = 5,
    image_size: int = 64,
    seed: int = 42,
    missing_label_ratio: float = 0.1,
    num_groups: int = 10,
) -> List[Dict]:
    """Generate a synthetic dataset for testing.

    Args:
        num_samples: Number of samples to generate.
        num_classes: Number of classes.
        image_size: Image size (square).
        seed: Random seed.
        missing_label_ratio: Ratio of samples with missing labels.
        num_groups: Number of groups (for group-aware sampling).

    Returns:
        List of synthetic records.
    """
    rng = np.random.default_rng(seed)
    records = []

    for i in range(num_samples):
        # Generate image
        img_seed = seed + i
        image = generate_synthetic_image(size=image_size, seed=img_seed)

        # Generate labels
        morphology_label = int(rng.integers(0, num_classes))
        disease_label = int(rng.integers(0, 2))

        # Apply missing labels
        if rng.random() < missing_label_ratio:
            morphology_label = -1
        if rng.random() < missing_label_ratio:
            disease_label = -1

        # Generate group IDs
        group_id = f"group_{i % num_groups}"

        record = {
            "record_id": f"synth_{i:06d}",
            "image": image,
            "image_path": f"synthetic://{i}",
            "parent_image_id": f"parent_{i % num_groups}",
            "patient_id": f"patient_{i % num_groups}",
            "subject_id": f"subject_{i % num_groups}",
            "slide_id": f"slide_{i % num_groups}",
            "split": "train",  # Will be assigned by sampler
            "dataset_name": "synthetic",
            "labels": {
                "morphology": morphology_label,
                "disease": disease_label,
            },
            "group_id": group_id,
        }
        records.append(record)

    return records


def assign_splits(
    records: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> List[Dict]:
    """Assign splits to records ensuring group-aware splitting.

    Args:
        records: List of records.
        train_ratio: Training set ratio.
        val_ratio: Validation set ratio.
        test_ratio: Test ratio.
        seed: Random seed.

    Returns:
        Records with split assignments.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    rng = np.random.default_rng(seed)

    # Group by parent_image_id
    groups: Dict[str, List[Dict]] = {}
    for record in records:
        parent_id = record.get("parent_image_id", record["record_id"])
        if parent_id not in groups:
            groups[parent_id] = []
        groups[parent_id].append(record)

    # Shuffle groups
    group_ids = list(groups.keys())
    rng.shuffle(group_ids)

    # Assign splits to groups
    num_groups = len(group_ids)
    num_train = int(num_groups * train_ratio)
    num_val = int(num_groups * val_ratio)

    for i, group_id in enumerate(group_ids):
        if i < num_train:
            split = "train"
        elif i < num_train + num_val:
            split = "val"
        else:
            split = "test"

        for record in groups[group_id]:
            record["split"] = split

    return records
