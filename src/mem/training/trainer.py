"""CPU-safe synthetic trainer.

Implements the canonical ``Trainer`` / ``TrainerConfig`` API used by the
persistent Stage 4A.7 synthetic run. Computes real losses via
``MultiTaskLoss`` (with optional ``SupConLoss``), enforces finite
loss/gradient checks, gradient clipping, early stopping, and persists
best/last checkpoints plus structured metric history.

Safety guarantees:
- Only train and validation loaders are accepted. There is no test-loader
  access during training.
- AMP is disabled on CPU and the decision is logged.
- Metrics are real synthetic-run values, labeled "Synthetic runtime
  validation only."
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from mem.losses.supcon import MultiTaskLoss, SupConLoss
from mem.training.checkpointing import CheckpointManager
from mem.training.device import detect_device_capabilities
from mem.training.logging import JsonlLogger, TrainingLogger
from mem.training.seed import seed_everything


def _utcnow() -> str:
    return datetime.utcnow().isoformat()


@dataclass
class TrainerConfig:
    """Configuration for the synthetic trainer."""

    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 5
    grad_clip: float = 1.0
    device: str = "cpu"
    amp: bool = False
    accumulation_steps: int = 1
    seed: int = 42
    checkpoint_dir: Optional[str] = None
    log_dir: Optional[str] = None
    run_id: str = ""
    model_config_hash: str = ""
    split_lock_hash: str = ""
    supcon_enabled: bool = False
    supcon_temperature: float = 0.07
    supcon_label_source: str = "disease"
    supcon_lambda: float = 1.0
    task_configs: Dict[str, Any] = field(default_factory=dict)
    #: What the run's numbers are evidence of (e.g. "real-data validation, MLL23 val").
    metric_label: str = "Synthetic runtime validation only."

    def to_dict(self) -> dict:
        return asdict(self)


class Trainer:
    """Trainer for MEMRepresentationModel on synthetic data.

    Args:
        model: MEMRepresentationModel (or any nn.Module returning
            an object with ``.logits`` (dict) and ``.contrastive_embeddings``).
        train_loader: Training DataLoader (only this is used for fitting).
        val_loader: Validation DataLoader (used for validation/selection only).
        config: TrainerConfig.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: Any,
        val_loader: Any,
        config: TrainerConfig,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        if config.accumulation_steps < 1:
            raise ValueError(
                f"accumulation_steps must be >= 1, got {config.accumulation_steps}"
            )

        # Device-aware policy: real detection, not an assumption. A caller
        # requesting "cuda" on a CPU-only machine is honored by falling back
        # to CPU with an explicit, logged reason rather than silently
        # pretending the request succeeded.
        self.device_capabilities = detect_device_capabilities(amp_requested=config.amp)
        requested_cuda = config.device.lower().startswith("cuda")
        if requested_cuda and not self.device_capabilities.cuda_available:
            self.device = torch.device("cpu")
            self.device_capabilities.warnings.append(
                f"Requested device '{config.device}' but CUDA is unavailable; "
                "falling back to CPU."
            )
        elif requested_cuda:
            self.device = torch.device(config.device)
        else:
            self.device = torch.device("cpu")
        # Lazily-built backbones must exist before .to(device) and before the
        # optimizer collects parameters (otherwise they never train).
        if callable(getattr(self.model, "materialize", None)):
            self.model.materialize()
        self.model.to(self.device)

        # AMP policy: only ever enabled on an actually-available CUDA device.
        self.amp_enabled = self.device.type == "cuda" and self.device_capabilities.amp_enabled
        self.amp_reason = (
            self.device_capabilities.amp_reason
            or "AMP disabled: CPU-only execution (AMP requires CUDA)."
        )
        self.grad_scaler = (
            torch.cuda.amp.GradScaler() if self.amp_enabled else None
        )

        # Seed for reproducibility.
        self.seed_policy = seed_everything(config.seed, deterministic=True)

        # Optimizer / scheduler.
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = self._build_scheduler()
        opt_ids = {id(p) for g in self.optimizer.param_groups for p in g["params"]}
        missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in opt_ids]
        if missing:
            raise RuntimeError(f"{len(missing)} trainable parameters are not in the optimizer, e.g. {missing[:3]}")

        # Loss: MultiTaskLoss with optional SupCon.
        self.supcon_loss = (
            SupConLoss(temperature=config.supcon_temperature)
            if config.supcon_enabled
            else None
        )
        self.criterion = MultiTaskLoss(
            task_configs=config.task_configs,
            supcon_loss=self.supcon_loss,
            lambda_supcon=config.supcon_lambda,
        )

        # Checkpointing (optional).
        self.checkpoint_manager: Optional[CheckpointManager] = None
        if config.checkpoint_dir:
            self.checkpoint_manager = CheckpointManager(
                Path(config.checkpoint_dir),
                run_id=config.run_id,
            )

        # Logging (optional).
        self.events_logger: Optional[JsonlLogger] = None
        self.training_logger: Optional[TrainingLogger] = None
        if config.log_dir:
            log_dir = Path(config.log_dir)
            self.events_logger = JsonlLogger(log_dir / "events.jsonl")
            self.training_logger = TrainingLogger(log_dir / "training.jsonl")

        #: Optional callable(images_on_device, train=bool) -> tensor, applied before forward.
        self.batch_transform = None

        # State.
        self.history: List[Dict[str, Any]] = []
        self.lr_history: List[float] = []
        self.best_val_loss: Optional[float] = None
        self.best_epoch: int = 0
        self.epochs_completed: int = 0
        self.early_stopped: bool = False
        self.warnings: List[str] = []

    # ─── Scheduler ───────────────────────────────────────────────────

    def _build_scheduler(self) -> Any:
        """Linear warmup then cosine annealing."""
        total_epochs = max(1, self.config.epochs)
        warmup = max(0, self.config.warmup_epochs)

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            # Cosine decay from 1.0 to ~0 over the remaining epochs.
            progress = (epoch - warmup) / max(1, total_epochs - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _current_lr(self) -> float:
        for group in self.optimizer.param_groups:
            return float(group.get("lr", 0.0))
        return 0.0

    # ─── Logging helpers ─────────────────────────────────────────────

    def _log_event(self, event: str, **fields: Any) -> None:
        if self.events_logger is not None:
            self.events_logger.log_event(event, **fields)

    def _log_warning(self, message: str) -> None:
        self.warnings.append(message)
        if self.events_logger is not None:
            self.events_logger.log_warning(message)

    # ─── Training step ───────────────────────────────────────────────

    def _compute_loss(self, batch: Dict[str, Any]) -> tuple:
        """Forward + loss. Returns (loss, details, has_supcon).

        Runs under ``torch.autocast`` only when ``self.amp_enabled`` is
        True, which (per ``detect_device_capabilities``) can only ever be
        the case on an actually-available CUDA device — autocast is never
        entered on CPU, so this is a no-op context manager in every
        environment this stage was run in, but the device-aware precision
        policy is structurally real rather than hardcoded off.
        """
        images = batch["images"].to(self.device, non_blocking=True)
        if self.batch_transform is not None:  # e.g. GPU normalisation/augmentation of uint8 batches
            images = self.batch_transform(images, train=self.model.training)
        with torch.autocast(device_type=self.device.type, enabled=self.amp_enabled):
            output = self.model(images)

        # Labels/masks must live on the logits' device (previously left on CPU,
        # which fails on CUDA as soon as a boolean mask indexes the logits).
        labels = {k: v.to(self.device) for k, v in batch.get("labels", {}).items()}
        label_masks = {k: v.to(self.device) for k, v in batch.get("label_masks", {}).items()}

        # SupCon labels from the configured source task.
        supcon_labels = None
        supcon_mask = None
        if self.supcon_loss is not None:
            src = self.config.supcon_label_source
            if src in labels:
                supcon_labels = labels[src].to(self.device)
                supcon_mask = label_masks.get(src)

        loss, details = self.criterion(
            logits=output.logits,
            labels=labels,
            label_masks=label_masks,
            contrastive_features=output.contrastive_embeddings,
            supcon_labels=supcon_labels,
            supcon_mask=supcon_mask,
        )
        return loss, details

    def train_epoch(self, epoch: int) -> Dict[str, Any]:
        """Run one training epoch.

        Supports gradient accumulation: ``self.optimizer.step()`` fires every
        ``config.accumulation_steps`` batches *and* once more at the end of
        the epoch for a final, shorter accumulation group — a trailing
        partial group (e.g. 1-2 leftover batches when the loader length
        isn't a multiple of ``accumulation_steps``) must still update the
        model rather than having its accumulated gradient silently discarded.
        """
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0
        task_loss_acc: Dict[str, float] = {}
        skipped = 0

        accumulation_steps = max(1, self.config.accumulation_steps)
        self.optimizer.zero_grad()
        micro_steps_in_group = 0
        total_batches = len(self.train_loader) if hasattr(self.train_loader, "__len__") else None

        for batch_idx, batch in enumerate(self.train_loader):
            try:
                loss, details = self._compute_loss(batch)
            except Exception as exc:
                # Fail closed: a crashing batch is a bug or bad data, not a
                # recoverable condition (previously logged and skipped).
                self._log_warning(f"Batch {batch_idx} raised during loss computation: {exc}")
                raise

            if not torch.isfinite(loss):
                self._log_warning(
                    f"Non-finite loss at epoch {epoch}, batch {batch_idx}; skipping step."
                )
                skipped += 1
                continue

            # Scale by accumulation_steps so the *averaged* gradient over the
            # accumulation group matches a single step over the equivalent
            # larger batch, regardless of group size (including a shorter
            # trailing group).
            scaled = loss / accumulation_steps
            if self.grad_scaler is not None:
                self.grad_scaler.scale(scaled).backward()
            else:
                scaled.backward()
            micro_steps_in_group += 1

            is_last_batch = total_batches is not None and batch_idx == total_batches - 1
            group_complete = micro_steps_in_group >= accumulation_steps
            should_step = group_complete or is_last_batch

            # Always accumulate the real (unscaled) loss/metrics regardless
            # of whether this micro-batch ends an accumulation group.
            epoch_loss += float(loss.item())
            num_batches += 1
            for task_name, task_detail in details.get("task_details", {}).items():
                value = task_detail.get("loss")
                if isinstance(value, float):
                    task_loss_acc.setdefault(task_name, 0.0)
                    task_loss_acc[task_name] += value

            if not should_step:
                continue

            if self.grad_scaler is not None:
                self.grad_scaler.unscale_(self.optimizer)  # real-scale grads for checks/clipping
            # Finite gradient check.
            grad_ok = True
            for param in self.model.parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    grad_ok = False
                    break
            if not grad_ok:
                self._log_warning(
                    f"Non-finite gradient at epoch {epoch}, batch {batch_idx}; skipping step."
                )
                if self.grad_scaler is not None:
                    self.grad_scaler.update()  # lets the scaler back off after overflow
                self.optimizer.zero_grad()
                micro_steps_in_group = 0
                skipped += 1
                continue

            # Gradient clipping.
            if self.config.grad_clip is not None and self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.grad_clip
                )

            if self.grad_scaler is not None:
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()
            micro_steps_in_group = 0

        avg_loss = epoch_loss / max(1, num_batches)
        avg_task_losses = {
            name: value / max(1, num_batches) for name, value in task_loss_acc.items()
        }
        return {
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_batches": num_batches,
            "skipped_batches": skipped,
            "task_losses": avg_task_losses,
            "learning_rate": self._current_lr(),
        }

    # ─── Validation step ─────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> Dict[str, Any]:
        """Run validation (model selection only; never used for fitting)."""
        self.model.eval()
        val_loss = 0.0
        num_batches = 0
        task_loss_acc: Dict[str, float] = {}

        for batch in self.val_loader:
            try:
                loss, details = self._compute_loss(batch)
            except Exception as exc:
                self._log_warning(f"Validation batch raised: {exc}")
                raise

            if not torch.isfinite(loss):
                self._log_warning("Non-finite validation loss encountered.")
                continue

            val_loss += float(loss.item())
            num_batches += 1
            for task_name, task_detail in details.get("task_details", {}).items():
                value = task_detail.get("loss")
                if isinstance(value, float):
                    task_loss_acc.setdefault(task_name, 0.0)
                    task_loss_acc[task_name] += value

        if num_batches == 0:
            raise RuntimeError("Validation produced no usable batches; refusing to report a validation loss")
        avg_val_loss = val_loss / num_batches
        avg_task_losses = {
            name: value / max(1, num_batches) for name, value in task_loss_acc.items()
        }
        return {
            "val_loss": avg_val_loss,
            "val_batches": num_batches,
            "task_losses": avg_task_losses,
        }

    # ─── Checkpointing ─────────────────────────────────────────────────

    def _save_checkpoints(self, epoch: int, val_loss: float) -> Dict[str, Any]:
        """Save best/last checkpoints if a checkpoint manager is present."""
        if self.checkpoint_manager is None:
            return {}
        architecture_info = getattr(self.model, "get_model_info", lambda: {})()
        return self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.grad_scaler,
            epoch=epoch,
            val_loss=val_loss,
            model_config_hash=self.config.model_config_hash,
            split_lock_hash=self.config.split_lock_hash,
            architecture_info=architecture_info,
        )

    def resume_from_checkpoint(self, checkpoint_path: Path, verify: bool = True) -> Dict[str, Any]:
        """Resume training state from a trusted local checkpoint.

        Restores model, optimizer, scheduler, and (if present) AMP
        GradScaler state via the same fail-closed, hash-verified
        :meth:`CheckpointManager.load` used to save them. Sets
        ``self.best_val_loss``/``self.best_epoch`` and the checkpoint
        manager's running best so that early stopping and future "is this
        better" comparisons remain correct after resuming, and the next
        epoch continues rather than restarting from epoch 0.

        Args:
            checkpoint_path: Path to a ``.pt`` checkpoint previously written
                by this trainer's :class:`CheckpointManager`.
            verify: Whether to verify the SHA-256 integrity sidecar before
                loading (see ``CheckpointManager.load``); never disable this
                for a checkpoint whose origin is not fully trusted.

        Returns:
            Metadata about the restored checkpoint (epoch, run_id, etc.).

        Raises:
            RuntimeError: If no checkpoint directory/manager was configured
                for this trainer.
        """
        if self.checkpoint_manager is None:
            raise RuntimeError(
                "Cannot resume: no checkpoint_dir was configured for this Trainer."
            )
        info = self.checkpoint_manager.load(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.grad_scaler,
            verify=verify,
        )
        resumed_epoch = int(info.get("epoch", 0))
        self.epochs_completed = resumed_epoch + 1
        self.best_epoch = resumed_epoch
        if info.get("best_val_loss") is not None:
            self.best_val_loss = info["best_val_loss"]
            self.checkpoint_manager.best_val_loss = info["best_val_loss"]
        self._log_event("resumed_from_checkpoint", **info)
        return info

    # ─── Main training loop ────────────────────────────────────────────

    def train(self) -> Dict[str, Any]:
        """Run the full training loop.

        If :meth:`resume_from_checkpoint` was called first, training
        continues from the next epoch after the restored one rather than
        restarting at epoch 0 — genuine resume semantics, not merely a
        checkpoint that can be loaded for inference.

        Returns:
            Dictionary with metric history, best validation loss, epochs
            completed, learning-rate history, and warnings.
        """
        self._log_event(
            "run_start",
            epochs=self.config.epochs,
            device=str(self.device),
            amp_enabled=self.amp_enabled,
            amp_reason=self.amp_reason,
            supcon_enabled=self.config.supcon_enabled,
            resumed_from_epoch=self.epochs_completed if self.epochs_completed else None,
        )

        patience_counter = 0
        start_epoch = self.epochs_completed
        for epoch in range(start_epoch, self.config.epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()

            record = {
                **train_metrics,
                "val_loss": val_metrics["val_loss"],
                "val_task_losses": val_metrics["task_losses"],
            }
            self.history.append(record)
            self.lr_history.append(self._current_lr())
            self.epochs_completed = epoch + 1

            if self.training_logger is not None:
                self.training_logger.log_epoch(epoch, record)

            self._log_event("epoch_end", **record)

            # Step the scheduler.
            self.scheduler.step()

            # Checkpoint (best/last).
            self._save_checkpoints(epoch, val_metrics["val_loss"])

            # Early stopping on validation loss.
            current_val = val_metrics["val_loss"]
            if self.best_val_loss is None or current_val < self.best_val_loss:
                self.best_val_loss = current_val
                self.best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= max(1, self.config.patience):
                    self.early_stopped = True
                    self._log_event(
                        "early_stop",
                        epoch=epoch,
                        best_val_loss=self.best_val_loss,
                        best_epoch=self.best_epoch,
                    )
                    break

        result = {
            "status": "completed",
            "epochs_completed": self.epochs_completed,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "early_stopped": self.early_stopped,
            "history": self.history,
            "lr_history": self.lr_history,
            "train_loss": self.history[-1]["train_loss"] if self.history else None,
            "val_loss": self.history[-1]["val_loss"] if self.history else None,
            "final_task_losses": self.history[-1].get("task_losses", {}) if self.history else {},
            "amp_enabled": self.amp_enabled,
            "amp_reason": self.amp_reason,
            "device": str(self.device),
            "seed_policy": self.seed_policy,
            "warnings": list(self.warnings),
            "metric_label": self.config.metric_label,
        }

        self._log_event("run_end", **{
            "epochs_completed": result["epochs_completed"],
            "best_val_loss": result["best_val_loss"],
            "early_stopped": result["early_stopped"],
        })
        return result


# Backward-compatible alias. ``MEMTrainer`` previously referenced an incomplete
# implementation; it now points at the single canonical ``Trainer``.
MEMTrainer = Trainer
