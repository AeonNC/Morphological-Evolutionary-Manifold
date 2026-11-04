"""Checkpoint save/load with SHA-256 integrity sidecars.

CPU-safe. Trusted local checkpoint load only. Handles hash mismatch
on resume safely by failing closed (never silently trusting a corrupt
or tampered checkpoint).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def _utcnow() -> str:
    return datetime.utcnow().isoformat()


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 of a file in chunks."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


@dataclass
class CheckpointMetadata:
    """Metadata about a saved checkpoint."""
    run_id: str = ""
    epoch: int = 0
    best_val_loss: Optional[float] = None
    model_config_hash: str = ""
    split_lock_hash: str = ""
    architecture_info: Dict[str, Any] = field(default_factory=dict)
    optimizer_state_present: bool = False
    scheduler_state_present: bool = False
    scaler_state_present: bool = False
    checkpoint_kind: str = "last"  # "best" | "last"
    saved_at: str = ""
    sha256: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class CheckpointManager:
    """Manages best/last checkpoints with SHA-256 sidecars.

    Usage:
        mgr = CheckpointManager(run_dir / "checkpoints", run_id=run_id)
        mgr.save(model, optimizer, scheduler, epoch, val_loss,
                 model_config_hash=..., split_lock_hash=...,
                 architecture_info=...)
    """

    def __init__(self, checkpoint_dir: Path, run_id: str = "") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.best_val_loss: Optional[float] = None

    def _write_sidecar(self, checkpoint_path: Path) -> str:
        """Write the .sha256 sidecar and return the hash."""
        sha256 = compute_sha256(checkpoint_path)
        sidecar = checkpoint_path.with_suffix(checkpoint_path.suffix + ".sha256")
        sidecar.write_text(f"{sha256}  {checkpoint_path.name}\n", encoding="utf-8")
        return sha256

    def save(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        epoch: int = 0,
        val_loss: Optional[float] = None,
        model_config_hash: str = "",
        split_lock_hash: str = "",
        architecture_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save last (and, if improved, best) checkpoint.

        Returns:
            Dictionary with paths and hashes.
        """
        architecture_info = architecture_info or {}

        payload: Dict[str, Any] = {
            "run_id": self.run_id,
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "model_config_hash": model_config_hash,
            "split_lock_hash": split_lock_hash,
            "architecture_info": architecture_info,
            "saved_at": _utcnow(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        }

        # Last checkpoint (always saved).
        last_path = self.checkpoint_dir / "last_checkpoint.pt"
        torch.save(payload, last_path)
        last_sha256 = self._write_sidecar(last_path)

        last_meta = CheckpointMetadata(
            run_id=self.run_id,
            epoch=int(epoch),
            best_val_loss=val_loss,
            model_config_hash=model_config_hash,
            split_lock_hash=split_lock_hash,
            architecture_info=architecture_info,
            optimizer_state_present=optimizer is not None,
            scheduler_state_present=scheduler is not None,
            scaler_state_present=scaler is not None,
            checkpoint_kind="last",
            saved_at=_utcnow(),
            sha256=last_sha256,
        )

        best_path = None
        best_sha256 = None
        best_meta = None

        # Best checkpoint (saved only when val_loss improves).
        is_best = (
            val_loss is not None
            and (self.best_val_loss is None or val_loss < self.best_val_loss)
        )
        if is_best:
            self.best_val_loss = val_loss
            best_path = self.checkpoint_dir / "best_checkpoint.pt"
            torch.save(payload, best_path)
            best_sha256 = self._write_sidecar(best_path)
            best_meta = CheckpointMetadata(
                run_id=self.run_id,
                epoch=int(epoch),
                best_val_loss=val_loss,
                model_config_hash=model_config_hash,
                split_lock_hash=split_lock_hash,
                architecture_info=architecture_info,
                optimizer_state_present=optimizer is not None,
                scheduler_state_present=scheduler is not None,
                scaler_state_present=scaler is not None,
                checkpoint_kind="best",
                saved_at=_utcnow(),
                sha256=best_sha256,
            )

        # Persist checkpoint_metadata.json summarizing best/last.
        metadata = {
            "run_id": self.run_id,
            "last": last_meta.to_dict(),
            "best": (best_meta.to_dict() if best_meta is not None else None),
            "best_val_loss": self.best_val_loss,
        }
        meta_path = self.checkpoint_dir / "checkpoint_metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

        return {
            "last_path": str(last_path),
            "last_sha256": last_sha256,
            "best_path": str(best_path) if best_path is not None else None,
            "best_sha256": best_sha256,
            "is_best": is_best,
            "best_val_loss": self.best_val_loss,
        }

    def verify_hash(self, checkpoint_path: Path) -> bool:
        """Verify a checkpoint matches its SHA-256 sidecar.

        Returns:
            True if the sidecar exists and the hash matches.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            return False
        sidecar = checkpoint_path.with_suffix(checkpoint_path.suffix + ".sha256")
        if not sidecar.exists():
            return False
        expected = sidecar.read_text(encoding="utf-8").split()[0]
        return compute_sha256(checkpoint_path) == expected

    def load(
        self,
        checkpoint_path: Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Load a trusted local checkpoint.

        Fails closed if the hash sidecar is missing or does not match
        (when ``verify`` is True). Never loads untrusted/tampered weights.

        Args:
            checkpoint_path: Path to the .pt checkpoint.
            model: Model to load weights into.
            optimizer: Optional optimizer to restore.
            scheduler: Optional scheduler to restore.
            scaler: Optional GradScaler to restore.
            verify: Whether to verify the SHA-256 sidecar.

        Returns:
            Checkpoint payload metadata (epoch, run_id, etc.).

        Raises:
            FileNotFoundError: If the checkpoint or sidecar is missing.
            ValueError: If the hash verification fails.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        if verify and not self.verify_hash(checkpoint_path):
            raise ValueError(
                f"Checkpoint hash verification failed for {checkpoint_path}. "
                "Refusing to load a possibly tampered or corrupt checkpoint."
            )

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        model.load_state_dict(payload["model_state_dict"])
        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler is not None and payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])

        return {
            "epoch": payload.get("epoch", 0),
            "run_id": payload.get("run_id", ""),
            "best_val_loss": payload.get("best_val_loss"),
            "model_config_hash": payload.get("model_config_hash", ""),
            "split_lock_hash": payload.get("split_lock_hash", ""),
        }
