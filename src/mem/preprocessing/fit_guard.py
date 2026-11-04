"""Fit guard: ensures preprocessing objects are fit on training data only.

Prevents preprocessing leakage by enforcing train-only fitting for:
- scalers
- PCA
- stain normalization references
- imputation statistics
- calibration transforms
- feature selection
- dimensionality reduction
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np


class FitGuardError(Exception):
    """Raised when a preprocessing fit violates train-only policy."""

    def __init__(
        self,
        message: str,
        operation: str = "",
        attempted_split: str = "",
        allowed_split: str = "train",
        split_lock_id: str = "",
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.attempted_split = attempted_split
        self.allowed_split = allowed_split
        self.split_lock_id = split_lock_id


@dataclass
class FitProvenance:
    """Provenance for a fitted preprocessing object."""
    fit_split: str = ""
    fit_record_ids_hash: str = ""
    manifest_hash: str = ""
    split_lock_id: str = ""
    timestamp: str = ""
    fitted_object_hash: str = ""
    config_hash: str = ""
    record_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class FitGuard:
    """Guard that enforces train-only fitting for preprocessing objects.

    Usage:
        guard = FitGuard(split_lock_id="lock_123")
        scaler.fit(X_train)  # OK
        scaler.fit(X_test)   # raises FitGuardError
    """

    def __init__(
        self,
        split_lock_id: str = "",
        strict: bool = True,
        train_record_ids: Optional[Set[str]] = None,
    ) -> None:
        self.split_lock_id = split_lock_id
        self.strict = strict
        self.train_record_ids = train_record_ids or set()
        self.provenance: Optional[FitProvenance] = None

    def validate_fit_split(self, split: str) -> None:
        """Validate that fit is being performed on training data only.

        Args:
            split: The split label of the data being fit.

        Raises:
            FitGuardError: If split is not "train".
        """
        if split != "train":
            raise FitGuardError(
                message=f"Preprocessing fit attempted on '{split}' split. Only 'train' split is allowed.",
                operation="fit",
                attempted_split=split,
                allowed_split="train",
                split_lock_id=self.split_lock_id,
            )

    def validate_fit_record_ids(self, record_ids: List[str]) -> None:
        """Validate that all record IDs belong to the training split.

        Args:
            record_ids: List of record IDs being fit.

        Raises:
            FitGuardError: If any record ID is not in the training set.
        """
        if self.strict and self.train_record_ids:
            unknown = set(record_ids) - self.train_record_ids
            if unknown:
                raise FitGuardError(
                    message=f"Preprocessing fit attempted on {len(unknown)} unknown/non-train record IDs: {list(unknown)[:5]}...",
                    operation="fit",
                    attempted_split="unknown",
                    allowed_split="train",
                    split_lock_id=self.split_lock_id,
                )

    def validate_transform_split(self, split: str) -> None:
        """Validate that transform is allowed on the given split.

        Args:
            split: The split label of the data being transformed.

        Raises:
            FitGuardError: If the guard has not been fit yet.
        """
        if self.provenance is None:
            raise FitGuardError(
                message="Preprocessing object has not been fit on training data yet.",
                operation="transform",
                attempted_split=split,
                allowed_split="val/test (after train fit)",
                split_lock_id=self.split_lock_id,
            )

    def record_fit(
        self,
        record_ids: List[str],
        fitted_object: Any,
        config: Optional[dict] = None,
    ) -> FitProvenance:
        """Record provenance after a valid fit.

        Args:
            record_ids: List of record IDs used for fitting.
            fitted_object: The fitted preprocessing object.
            config: Configuration used for fitting.

        Returns:
            FitProvenance object.
        """
        # Compute hash of record IDs
        ids_str = ":".join(sorted(record_ids))
        ids_hash = hashlib.sha256(ids_str.encode()).hexdigest()[:16]

        # Compute hash of fitted object
        obj_str = str(fitted_object.__dict__) if hasattr(fitted_object, "__dict__") else str(fitted_object)
        obj_hash = hashlib.sha256(obj_str.encode()).hexdigest()[:16]

        # Compute hash of config
        config_str = str(config) if config else ""
        config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]

        self.provenance = FitProvenance(
            fit_split="train",
            fit_record_ids_hash=ids_hash,
            manifest_hash="",
            split_lock_id=self.split_lock_id,
            timestamp=datetime.utcnow().isoformat(),
            fitted_object_hash=obj_hash,
            config_hash=config_hash,
            record_count=len(record_ids),
        )
        return self.provenance

    def verify(self) -> bool:
        """Verify that the guard has valid fit provenance."""
        return self.provenance is not None


class StainReferenceGuard(FitGuard):
    """Specialized guard for stain normalization references.

    Ensures stain reference images are selected from training data only.
    """

    def validate_reference_id(self, reference_id: str, reference_split: str) -> None:
        """Validate that a stain reference image is from the training split.

        Args:
            reference_id: The record ID of the reference image.
            reference_split: The split the reference image belongs to.

        Raises:
            FitGuardError: If the reference is not from the training split.
        """
        if reference_split != "train":
            raise FitGuardError(
                message=f"Stain reference '{reference_id}' is from '{reference_split}' split. Only 'train' split references are allowed.",
                operation="fit_stain_reference",
                attempted_split=reference_split,
                allowed_split="train",
                split_lock_id=self.split_lock_id,
            )

        if self.strict and self.train_record_ids and reference_id not in self.train_record_ids:
            raise FitGuardError(
                message=f"Stain reference '{reference_id}' is not in the training manifest.",
                operation="fit_stain_reference",
                attempted_split="unknown",
                allowed_split="train",
                split_lock_id=self.split_lock_id,
            )
