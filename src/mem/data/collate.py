"""Safe collate function for multi-task batches.

Handles missing labels without converting them to class 0.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data._utils.collate import default_collate


def safe_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate a batch of samples with missing-label safety.

    Args:
        batch: List of sample dictionaries.

    Returns:
        Collated batch dictionary.
    """
    if not batch:
        raise ValueError("Cannot collate empty batch")

    # Collate images
    images = torch.stack([sample["image"] for sample in batch])

    # Collate metadata
    record_ids = [sample.get("record_id", "") for sample in batch]
    parent_image_ids = [sample.get("parent_image_id") for sample in batch]
    patient_ids = [sample.get("patient_id") for sample in batch]
    subject_ids = [sample.get("subject_id") for sample in batch]
    slide_ids = [sample.get("slide_id") for sample in batch]
    splits = [sample.get("split", "") for sample in batch]
    dataset_names = [sample.get("dataset_name", "") for sample in batch]

    # Collate labels with missing-label handling
    labels: Dict[str, torch.Tensor] = {}
    label_masks: Dict[str, torch.Tensor] = {}

    # Get all label keys from first sample
    if "labels" in batch[0]:
        label_keys = batch[0]["labels"].keys()
        for key in label_keys:
            values = []
            mask = []
            for sample in batch:
                label_value = sample.get("labels", {}).get(key, -1)
                values.append(label_value)
                # Mask: 1 if label is present, 0 if missing
                mask.append(1 if label_value >= 0 else 0)

            labels[key] = torch.tensor(values, dtype=torch.long)
            label_masks[key] = torch.tensor(mask, dtype=torch.bool)

    return {
        "images": images,
        "record_ids": record_ids,
        "parent_image_ids": parent_image_ids,
        "patient_ids": patient_ids,
        "subject_ids": subject_ids,
        "slide_ids": slide_ids,
        "splits": splits,
        "dataset_names": dataset_names,
        "labels": labels,
        "label_masks": label_masks,
    }
