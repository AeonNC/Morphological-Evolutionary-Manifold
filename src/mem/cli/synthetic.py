"""Canonical persistent synthetic-run pipeline (Stage 4A.7).

Executes a real, persistent synthetic training run and produces an
auditable output bundle under ``outputs/runs/<run_id>/``.

Safety guarantees:
- Synthetic data only. No real medical data, no downloads, no network.
- Train + validation only during training. The test split is generated
  for fingerprinting/split-lock purposes but is NEVER used for fitting,
  early stopping, calibration, or model selection.
- Calibration is fit on validation logits/labels only.
- All metrics are labeled "Synthetic runtime validation only."
- The run fails closed: any exception records a failure artifact and
  marks the manifest failed without producing an accepted report.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

import numpy as np
import torch
from torch.utils.data import DataLoader

from mem.data.collate import safe_collate
from mem.data.datasets import SyntheticCellDataset
from mem.data.synthetic import assign_splits, generate_synthetic_dataset
from mem.embeddings.schema import EmbeddingRecord
from mem.evaluation.calibration import TemperatureScaler
from mem.governance.artifact_inventory import (
    ArtifactInventory,
    compute_file_hash,
)
from mem.governance.claim_linter import ClaimLinter
from mem.governance.run_manifest import RunManifest, create_run_id, get_environment_info
from mem.governance.split_lock import SplitLock
from mem.models.wrapper import MEMRepresentationModel
from mem.reporting.release_gate import ReleaseGateVerifier
from mem.reporting.report_builder import ReportBuilder
from mem.training.checkpointing import CheckpointManager, compute_sha256
from mem.training.device import detect_device_capabilities
from mem.training.logging import write_console_summary
from mem.training.seed import seed_everything, seed_policy_record
from mem.training.trainer import Trainer, TrainerConfig
from mem.utils.io import safe_save_json

SYNTHETIC_DISCLAIMER = (
    "This run used synthetic data only. It does not constitute medical-model "
    "training, diagnostic performance, clinical validation, or biological inference."
)

METRIC_LABEL = "Synthetic runtime validation only."


def _utcnow() -> str:
    return datetime.utcnow().isoformat()


# ─── Configuration validation ─────────────────────────────────


def validate_config(config: Dict[str, Any]) -> List[str]:
    """Validate a synthetic run configuration.

    Returns:
        List of error strings. Empty means valid.
    """
    errors: List[str] = []
    for section in ("data", "model", "training"):
        if section not in config:
            errors.append(f"Missing required config section: {section}")
    if "data" in config:
        data = config["data"]
        for key in ("num_samples", "num_classes", "image_size"):
            if key not in data:
                errors.append(f"Missing data.{key}")
    if "model" in config:
        model = config["model"]
        for key in ("backbone", "embedding_dim", "projection_dim"):
            if key not in model:
                errors.append(f"Missing model.{key}")
    if "training" in config:
        training = config["training"]
        for key in ("epochs", "batch_size", "learning_rate"):
            if key not in training:
                errors.append(f"Missing training.{key}")
    return errors


def validate_output_root(output_dir: Path) -> Dict[str, Any]:
    """Validate that the output root is safe and writable."""
    output_dir = Path(output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / ".write_probe"
        probe.write_text("probe")
        probe.unlink()
    except Exception as exc:  # pragma: no cover - environment specific
        return {"writable": False, "error": str(exc)}
    return {"writable": True, "path": str(output_dir)}


# ─── Synthetic dataset fingerprint ────────────────────────────


def compute_synthetic_fingerprint(
    records: List[Dict[str, Any]],
    dataset_name: str = "synthetic",
) -> Dict[str, Any]:
    """Compute a deterministic fingerprint over synthetic records.

    The fingerprint hashes record ids, split assignments, and labels so
    that any change to the synthetic data or split is detectable.
    """
    hasher = hashlib.sha256()
    split_counts: Dict[str, int] = {}
    for record in sorted(records, key=lambda r: r.get("record_id", "")):
        rid = record.get("record_id", "")
        split = record.get("split", "")
        labels = record.get("labels", {})
        split_counts[split] = split_counts.get(split, 0) + 1
        payload = json.dumps(
            {"record_id": rid, "split": split, "labels": labels},
            sort_keys=True,
        )
        hasher.update(payload.encode())

    return {
        "dataset_name": dataset_name,
        "dataset_type": "synthetic",
        "dataset_version": "synthetic-1.0",
        "record_count": len(records),
        "split_counts": split_counts,
        "sha256": hasher.hexdigest(),
        "created_at": _utcnow(),
        "real_data": False,
        "note": "Fingerprint computed over deterministic synthetic records.",
    }


def build_synthetic_split_lock(
    records: List[Dict[str, Any]],
    fingerprint: Dict[str, Any],
    seed: int,
    manifest_hash: str = "",
) -> SplitLock:
    """Build and lock a synthetic SplitLock.

    The split lock groups records by their highest-precedence protected
    identifier (parent_image_id for synthetic data) and records that no
    protected group crosses splits.
    """
    from mem.constants import PROTECTED_SPLIT_HIERARCHY

    group_identifiers: Dict[str, List[str]] = {}
    for record in records:
        group_key = None
        for field_name in PROTECTED_SPLIT_HIERARCHY:
            value = record.get(field_name)
            if value not in (None, "", "unknown"):
                group_key = f"{field_name}:{value}"
                break
        if group_key is None:
            group_key = f"parent_image_id:{record.get('parent_image_id', 'unknown')}"
        group_identifiers.setdefault(group_key, []).append(record.get("record_id", ""))

    lock = SplitLock(
        manifest_hash=manifest_hash,
        dataset_fingerprints={"synthetic": fingerprint["sha256"]},
        seed=seed,
        group_identifiers=group_identifiers,
    )
    lock.lock()
    return lock


# ─── Embedding extraction ─────────────────────────────────────


def extract_validation_embeddings(
    model: MEMRepresentationModel,
    val_loader: DataLoader,
    run_id: str,
    model_checkpoint_hash: str,
    model_config_hash: str,
    split_lock_hash: str,
    device: str = "cpu",
) -> List[EmbeddingRecord]:
    """Extract validation embeddings with full provenance.

    Also returns per-task logits/labels (via the returned records'
    ``available_task_logits``) for downstream calibration.
    """
    model.eval()
    records: List[EmbeddingRecord] = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["images"].to(device)
            output = model(images)

            # Precompute task probabilities and uncertainty.
            task_probs: Dict[str, torch.Tensor] = {}
            for task_name, logits in output.logits.items():
                task_probs[task_name] = torch.softmax(logits, dim=-1)

            batch_size = images.size(0)
            for i in range(batch_size):
                embedding_vector = output.embeddings[i].cpu().numpy().tolist()
                contrastive_vector = output.contrastive_embeddings[i].cpu().numpy().tolist()

                task_logits = {
                    name: logits[i].cpu().numpy().tolist()
                    for name, logits in output.logits.items()
                }
                task_probabilities = {
                    name: probs[i].cpu().numpy().tolist()
                    for name, probs in task_probs.items()
                }

                # Predictive entropy over the first available task.
                uncertainty = None
                if task_probs:
                    first = next(iter(task_probs.values()))
                    p = first[i].cpu().numpy()
                    uncertainty = float(-(p * np.log(p + 1e-10)).sum())

                record_id = batch["record_ids"][i]
                embedding_id = "emb_" + hashlib.sha256(
                    str(record_id).encode()
                ).hexdigest()[:12]

                records.append(EmbeddingRecord(
                    embedding_id=embedding_id,
                    record_id=record_id,
                    dataset_name=batch["dataset_names"][i],
                    dataset_version="synthetic-1.0",
                    source_image_id=record_id,
                    parent_image_id=batch["parent_image_ids"][i],
                    patient_id=batch["patient_ids"][i],
                    subject_id=batch["subject_ids"][i],
                    slide_id=batch["slide_ids"][i],
                    split=batch["splits"][i],
                    split_lock_id=split_lock_hash,
                    preprocessing_branch="raw",
                    quality_status="OK",
                    model_run_id=run_id,
                    model_checkpoint_hash=model_checkpoint_hash,
                    model_config_hash=model_config_hash,
                    backbone_name=model.backbone_name,
                    embedding_dimension=len(embedding_vector),
                    embedding_vector=embedding_vector,
                    contrastive_embedding_vector=contrastive_vector,
                    available_task_logits=task_logits,
                    available_task_probabilities=task_probabilities,
                    uncertainty_value=uncertainty,
                    ood_status="not_evaluated",
                    created_at=_utcnow(),
                ))

    return records


def save_embeddings(
    records: List[EmbeddingRecord],
    embeddings_dir: Path,
    run_id: str,
) -> Dict[str, Any]:
    """Persist embeddings as NPZ + JSONL + schema + summary."""
    embeddings_dir = Path(embeddings_dir)
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    vectors = np.array([r.embedding_vector for r in records], dtype=np.float32)
    contrastive = np.array(
        [r.contrastive_embedding_vector for r in records], dtype=np.float32
    )
    record_ids = np.array([r.record_id for r in records])

    npz_path = embeddings_dir / "validation_embeddings.npz"
    np.savez_compressed(
        npz_path,
        embedding_vectors=vectors,
        contrastive_vectors=contrastive,
        record_ids=record_ids,
    )

    # JSONL metadata (vectors excluded).
    jsonl_path = embeddings_dir / "validation_embeddings.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for record in records:
            meta = record.to_dict()
            meta.pop("embedding_vector", None)
            meta.pop("contrastive_embedding_vector", None)
            f.write(json.dumps(meta, default=str) + "\n")

    # Schema.
    dim = records[0].embedding_dimension if records else 0
    schema = {
        "format": "npz+jsonl",
        "embedding_dimension": dim,
        "num_records": len(records),
        "split": "val",
        "run_id": run_id,
        "npz_arrays": ["embedding_vectors", "contrastive_vectors", "record_ids"],
        "jsonl_fields": sorted(
            k for k in records[0].to_dict().keys()
        ) if records else [],
        "provenance": {
            "model_run_id": run_id,
            "split": "val",
            "synthetic": True,
        },
        "created_at": _utcnow(),
    }
    (embeddings_dir / "embedding_schema.json").write_text(
        json.dumps(schema, indent=2, default=str), encoding="utf-8"
    )

    # Summary.
    summary = {
        "num_records": len(records),
        "embedding_dimension": dim,
        "vector_shape": list(vectors.shape),
        "contrastive_shape": list(contrastive.shape),
        "finite_check": bool(
            np.isfinite(vectors).all() and np.isfinite(contrastive).all()
        ) if records else True,
        "run_id": run_id,
        "created_at": _utcnow(),
    }
    (embeddings_dir / "embedding_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    return {
        "npz": str(npz_path),
        "jsonl": str(jsonl_path),
        "schema": str(embeddings_dir / "embedding_schema.json"),
        "summary": str(embeddings_dir / "embedding_summary.json"),
        "num_records": len(records),
        "embedding_dimension": dim,
    }


# ─── Calibration ──────────────────────────────────────────────


def fit_calibration(
    model: MEMRepresentationModel,
    val_loader: DataLoader,
    task_configs: Dict[str, Any],
    calibration_dir: Path,
    run_id: str,
) -> Dict[str, Any]:
    """Fit temperature scaling on validation logits/labels only.

    Returns:
        Calibration provenance dictionary.
    """
    calibration_dir = Path(calibration_dir)
    calibration_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    # Collect validation logits and labels per task.
    logits_by_task: Dict[str, List[torch.Tensor]] = {}
    labels_by_task: Dict[str, List[torch.Tensor]] = {}
    masks_by_task: Dict[str, List[torch.Tensor]] = {}

    with torch.no_grad():
        for batch in val_loader:
            images = batch["images"]
            output = model(images)
            for task_name, logits in output.logits.items():
                logits_by_task.setdefault(task_name, []).append(logits.cpu())
                labels_by_task.setdefault(task_name, []).append(
                    batch["labels"][task_name]
                )
                masks_by_task.setdefault(task_name, []).append(
                    batch["label_masks"][task_name]
                )

    provenance: Dict[str, Any] = {
        "run_id": run_id,
        "fit_split": "val",
        "method": "temperature_scaling",
        "guard": "validation_only",
        "tasks": {},
        "status": "completed",
        "created_at": _utcnow(),
        "synthetic": True,
        "note": "Calibration fit on validation split only. Synthetic runtime validation only.",
    }

    metrics: Dict[str, Any] = {}
    reliability: Dict[str, Any] = {}
    scaler_info: Dict[str, Any] = {}

    for task_name in logits_by_task:
        logits = torch.cat(logits_by_task[task_name])
        labels = torch.cat(labels_by_task[task_name])
        masks = torch.cat(masks_by_task[task_name])

        valid = masks.bool() & (labels >= 0)
        num_classes = logits.size(-1)

        if valid.sum().item() < 2 or num_classes < 2:
            provenance["tasks"][task_name] = {
                "status": "skipped_insufficient_valid_labels",
                "valid_samples": int(valid.sum().item()),
            }
            continue

        valid_logits = logits[valid]
        valid_labels = labels[valid]

        scaler = TemperatureScaler()
        fit_result = scaler.fit(valid_logits, valid_labels, split="val")

        # Evaluation must not track gradients.
        with torch.no_grad():
            task_metrics = scaler.compute_metrics(valid_logits, valid_labels)

            provenance["tasks"][task_name] = {
                "status": "fitted",
                "temperature": fit_result["temperature"],
                "valid_samples": int(valid.sum().item()),
                "fit_split": "val",
            }
            metrics[task_name] = task_metrics
            scaler_info[task_name] = {
                "temperature": fit_result["temperature"],
                "fitted": True,
                "fit_split": "val",
            }

            # Reliability data (confidence vs accuracy bins).
            probs = scaler.calibrate(valid_logits)
            confidences = probs.max(dim=1)[0].numpy()
            predictions = probs.argmax(dim=1).numpy()
            accuracies = (predictions == valid_labels.numpy()).astype(float)
            bins = np.linspace(0.0, 1.0, 11)
            bin_data = []
            for i in range(len(bins) - 1):
                in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
                if in_bin.sum() > 0:
                    bin_data.append({
                        "bin": i,
                        "confidence": float(confidences[in_bin].mean()),
                        "accuracy": float(accuracies[in_bin].mean()),
                        "count": int(in_bin.sum()),
                    })
            reliability[task_name] = {
                "bins": bin_data,
                "num_bins": 10,
            }

    # Persist calibration artifacts.
    (calibration_dir / "calibration_provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str), encoding="utf-8"
    )
    (calibration_dir / "temperature_scaler.json").write_text(
        json.dumps({
            "run_id": run_id,
            "fit_split": "val",
            "scalers": scaler_info,
            "created_at": _utcnow(),
        }, indent=2, default=str),
        encoding="utf-8",
    )
    (calibration_dir / "reliability_data.json").write_text(
        json.dumps({
            "run_id": run_id,
            "reliability": reliability,
            "created_at": _utcnow(),
            "note": "Synthetic runtime validation only.",
        }, indent=2, default=str),
        encoding="utf-8",
    )

    return {
        "provenance": provenance,
        "metrics": metrics,
        "reliability": reliability,
        "calibration_dir": str(calibration_dir),
    }


# ─── Figures ──────────────────────────────────────────────────


def generate_figures(
    history: List[Dict[str, Any]],
    reliability: Dict[str, Any],
    figures_dir: Path,
) -> Dict[str, Any]:
    """Generate synthetic-run figures (loss curve, metric curve, reliability).

    If a figure cannot be created, a structured placeholder is written
    explaining why. No model-performance figures are fabricated.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    figure_manifest: List[Dict[str, Any]] = []

    def _placeholder(name: str, reason: str) -> None:
        figure_manifest.append({
            "name": name,
            "path": f"{name}.png",
            "status": "placeholder",
            "placeholder_reason": reason,
        })

    # Loss curve.
    try:
        epochs = [h["epoch"] for h in history]
        train_losses = [h.get("train_loss") for h in history]
        val_losses = [h.get("val_loss") for h in history]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, train_losses, marker="o", label="train loss")
        ax.plot(epochs, val_losses, marker="s", label="val loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("Synthetic runtime loss (validation only)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "loss_curve.png", dpi=100)
        plt.close(fig)
        figure_manifest.append({
            "name": "loss_curve",
            "path": "loss_curve.png",
            "status": "generated",
            "caption": "Synthetic runtime loss curve. Synthetic runtime validation only.",
        })
    except Exception as exc:
        _placeholder("loss_curve", f"figure generation failed: {exc}")

    # Metric curve (learning rate + val loss).
    try:
        epochs = [h["epoch"] for h in history]
        val_losses = [h.get("val_loss") for h in history]
        lrs = [h.get("learning_rate") for h in history]
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(epochs, val_losses, marker="s", color="tab:blue", label="val loss")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("val loss", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(epochs, lrs, marker="^", color="tab:orange", label="learning rate")
        ax2.set_ylabel("learning rate", color="tab:orange")
        ax1.set_title("Synthetic runtime metric curve (validation only)")
        fig.tight_layout()
        fig.savefig(figures_dir / "metric_curve.png", dpi=100)
        plt.close(fig)
        figure_manifest.append({
            "name": "metric_curve",
            "path": "metric_curve.png",
            "status": "generated",
            "caption": "Synthetic runtime metric curve. Synthetic runtime validation only.",
        })
    except Exception as exc:
        _placeholder("metric_curve", f"figure generation failed: {exc}")

    # Reliability diagram (only if calibration produced valid data).
    reliability_available = bool(reliability) and any(
        v.get("bins") for v in reliability.values()
    )
    if reliability_available:
        try:
            first_task = next(iter(reliability.keys()))
            bins = reliability[first_task]["bins"]
            conf = [b["confidence"] for b in bins]
            acc = [b["accuracy"] for b in bins]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
            ax.plot(conf, acc, marker="o", color="tab:blue", label=first_task)
            ax.set_xlabel("confidence")
            ax.set_ylabel("accuracy")
            ax.set_title("Synthetic reliability diagram (validation only)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures_dir / "reliability_diagram.png", dpi=100)
            plt.close(fig)
            figure_manifest.append({
                "name": "reliability_diagram",
                "path": "reliability_diagram.png",
                "status": "generated",
                "caption": "Synthetic reliability diagram. Synthetic runtime validation only.",
            })
        except Exception as exc:
            _placeholder("reliability_diagram", f"figure generation failed: {exc}")
    else:
        _placeholder(
            "reliability_diagram",
            "calibration produced no valid reliability data (insufficient valid labels)",
        )

    (figures_dir / "figure_manifest.json").write_text(
        json.dumps({
            "figures": figure_manifest,
            "metric_label": METRIC_LABEL,
            "created_at": _utcnow(),
        }, indent=2, default=str),
        encoding="utf-8",
    )

    return {"figure_manifest": figure_manifest, "figures_dir": str(figures_dir)}


# ─── Tables ───────────────────────────────────────────────────


def generate_tables(
    manifest: RunManifest,
    model_info: Dict[str, Any],
    task_configs: Dict[str, Any],
    dataset_summary: Dict[str, Any],
    tables_dir: Path,
) -> Dict[str, Any]:
    """Generate CSV summary tables and a table manifest."""
    import csv

    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    table_manifest: List[Dict[str, Any]] = []

    # Run summary.
    run_summary_path = tables_dir / "run_summary.csv"
    run_rows = [
        {"field": "run_id", "value": manifest.run_id},
        {"field": "stage", "value": manifest.stage},
        {"field": "mode", "value": manifest.mode},
        {"field": "status", "value": manifest.status},
        {"field": "seed", "value": manifest.seed},
        {"field": "device", "value": manifest.device},
        {"field": "cuda_available", "value": manifest.cuda_available},
        {"field": "amp_enabled", "value": manifest.amp_enabled},
        {"field": "dataset_type", "value": manifest.dataset_type},
        {"field": "epochs_completed", "value": manifest.model_metadata.get("epochs_completed", "")},
        {"field": "best_val_loss", "value": manifest.model_metadata.get("best_val_loss", "")},
        {"field": "metric_label", "value": METRIC_LABEL},
        {"field": "acceptance_status", "value": manifest.acceptance_status},
    ]
    with open(run_summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["field", "value"])
        writer.writeheader()
        writer.writerows(run_rows)
    table_manifest.append({
        "name": "run_summary", "path": "run_summary.csv",
        "title": "Synthetic run summary (validation only)",
    })

    # Model summary.
    model_summary_path = tables_dir / "model_summary.csv"
    model_rows = [
        {"field": "model_name", "value": manifest.model_name},
        {"field": "backbone_name", "value": manifest.backbone_name},
        {"field": "embedding_dim", "value": model_info.get("embedding_dim", "")},
        {"field": "projection_dim", "value": model_info.get("projection_dim", "")},
        {"field": "gla_enabled", "value": model_info.get("gla_enabled", "")},
        {"field": "total_parameters", "value": model_info.get("total_parameters", "")},
        {"field": "trainable_parameters", "value": model_info.get("trainable_parameters", "")},
    ]
    with open(model_summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["field", "value"])
        writer.writeheader()
        writer.writerows(model_rows)
    table_manifest.append({
        "name": "model_summary", "path": "model_summary.csv",
        "title": "Synthetic model architecture summary",
    })

    # Task summary.
    task_summary_path = tables_dir / "task_summary.csv"
    task_rows = []
    for task_name, cfg in task_configs.items():
        task_rows.append({
            "task": task_name,
            "enabled": cfg.get("enabled", False),
            "type": cfg.get("type", ""),
            "num_classes": cfg.get("num_classes", ""),
            "loss_weight": cfg.get("loss_weight", ""),
        })
    with open(task_summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["task", "enabled", "type", "num_classes", "loss_weight"]
        )
        writer.writeheader()
        writer.writerows(task_rows)
    table_manifest.append({
        "name": "task_summary", "path": "task_summary.csv",
        "title": "Synthetic enabled-task summary",
    })

    (tables_dir / "table_manifest.json").write_text(
        json.dumps({
            "tables": table_manifest,
            "metric_label": METRIC_LABEL,
            "created_at": _utcnow(),
        }, indent=2, default=str),
        encoding="utf-8",
    )

    return {"table_manifest": table_manifest, "tables_dir": str(tables_dir)}


# ─── Metrics ──────────────────────────────────────────────────


def generate_metrics(
    train_results: Dict[str, Any],
    calibration_metrics: Dict[str, Any],
    metrics_dir: Path,
) -> Dict[str, Any]:
    """Persist train/validation metrics as JSON, CSV, and summary MD."""
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    history = train_results.get("history", [])

    train_metrics = {
        "metric_label": METRIC_LABEL,
        "status": train_results.get("status"),
        "epochs_completed": train_results.get("epochs_completed"),
        "train_loss": train_results.get("train_loss"),
        "best_val_loss": train_results.get("best_val_loss"),
        "best_epoch": train_results.get("best_epoch"),
        "early_stopped": train_results.get("early_stopped"),
        "final_task_losses": train_results.get("final_task_losses", {}),
        "amp_enabled": train_results.get("amp_enabled"),
        "device": train_results.get("device"),
    }
    (metrics_dir / "train_metrics.json").write_text(
        json.dumps(train_metrics, indent=2, default=str), encoding="utf-8"
    )

    validation_metrics = {
        "metric_label": METRIC_LABEL,
        "val_loss": train_results.get("val_loss"),
        "best_val_loss": train_results.get("best_val_loss"),
        "val_task_losses": history[-1].get("val_task_losses", {}) if history else {},
    }
    (metrics_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2, default=str), encoding="utf-8"
    )

    calibration_metrics_out = {
        "metric_label": METRIC_LABEL,
        "fit_split": "val",
        "tasks": calibration_metrics,
    }
    (metrics_dir / "calibration_metrics.json").write_text(
        json.dumps(calibration_metrics_out, indent=2, default=str), encoding="utf-8"
    )

    # Metrics history CSV.
    csv_path = metrics_dir / "metrics_history.csv"
    if history:
        fieldnames = ["epoch", "train_loss", "val_loss", "learning_rate"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for h in history:
                writer.writerow({
                    "epoch": h.get("epoch"),
                    "train_loss": h.get("train_loss"),
                    "val_loss": h.get("val_loss"),
                    "learning_rate": h.get("learning_rate"),
                })
    else:
        csv_path.write_text("epoch,train_loss,val_loss,learning_rate\n", encoding="utf-8")

    # Metrics summary markdown.
    summary_lines = [
        "# Metrics Summary",
        "",
        f"**Label:** {METRIC_LABEL}",
        "",
        "This run used synthetic data only. It does not constitute medical-model "
        "training, diagnostic performance, clinical validation, or biological inference.",
        "",
        f"- Epochs completed: {train_results.get('epochs_completed')}",
        f"- Train loss: {train_results.get('train_loss')}",
        f"- Best validation loss: {train_results.get('best_val_loss')}",
        f"- Early stopped: {train_results.get('early_stopped')}",
        "",
    ]
    (metrics_dir / "metrics_summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    return {
        "train_metrics": str(metrics_dir / "train_metrics.json"),
        "validation_metrics": str(metrics_dir / "validation_metrics.json"),
        "calibration_metrics": str(metrics_dir / "calibration_metrics.json"),
        "metrics_history": str(csv_path),
    }


# ─── Dependency versions ──────────────────────────────────────


def get_dependency_versions() -> Dict[str, str]:
    """Capture versions of key runtime dependencies."""
    packages = [
        "torch", "torchvision", "numpy", "pandas", "scipy",
        "matplotlib", "pydantic", "yaml", "PIL", "typer", "rich",
    ]
    versions: Dict[str, str] = {}
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


# ─── Model config hash ────────────────────────────────────────


def compute_model_config_hash(
    backbone: str,
    embedding_dim: int,
    projection_dim: int,
    use_gla: bool,
    dropout: float,
    task_configs: Dict[str, Any],
) -> str:
    """Compute a stable hash of the model configuration."""
    payload = json.dumps({
        "backbone": backbone,
        "embedding_dim": embedding_dim,
        "projection_dim": projection_dim,
        "use_gla": use_gla,
        "dropout": dropout,
        "task_configs": task_configs,
    }, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


# ─── Main pipeline ────────────────────────────────────────────


def run_synthetic_representation(
    config_path: Path,
    output_dir: Path,
    seed: int = 42,
    device: str = "cpu",
    allow_overwrite: bool = False,
) -> Path:
    """Run a persistent synthetic representation training run.

    Args:
        config_path: Path to the YAML config.
        output_dir: Run directory (artifacts are written directly here).
        seed: Random seed.
        device: Device to use (cpu/cuda).
        allow_overwrite: Whether to overwrite an existing run directory.

    Returns:
        Path to the run directory.

    Raises:
        FileExistsError: If the run directory exists and overwrite is not allowed.
        FileNotFoundError: If the config does not exist.
        ValueError: If the config is invalid.
    """
    config_path = Path(config_path)
    output_dir = Path(output_dir)

    # 1. Validate configuration.
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    config_errors = validate_config(config)
    if config_errors:
        raise ValueError("Invalid config: " + "; ".join(config_errors))

    # 2. Validate output root.
    writability = validate_output_root(output_dir)
    if not writability.get("writable"):
        raise OSError(f"Output directory not writable: {output_dir} ({writability.get('error')})")

    # 3. Overwrite protection.
    run_dir = output_dir
    if run_dir.exists() and any(run_dir.iterdir()):
        if not allow_overwrite:
            raise FileExistsError(
                f"Run directory already exists and is not empty: {run_dir}. "
                "Use --allow-overwrite to overwrite (this is recorded in the manifest)."
            )
        overwrite_note = f"Overwrite explicitly allowed for {run_dir}"
    else:
        overwrite_note = ""

    run_dir.mkdir(parents=True, exist_ok=True)

    # Unique run ID (recorded in the manifest).
    run_id = create_run_id()

    # Environment / device capabilities.
    env_info = get_environment_info()
    device_caps = detect_device_capabilities(
        amp_requested=config.get("training", {}).get("amp", False)
    )
    # Enforce the requested device if CPU; never silently select CUDA.
    selected_device = device if device in ("cpu", "cuda") else device_caps.device_selected
    if selected_device == "cuda" and not device_caps.cuda_available:
        selected_device = "cpu"

    # Command string for the manifest.
    command = (
        f"python -m mem.cli run-synthetic-representation "
        f"--config {config_path} --output-dir {output_dir} "
        f"--seed {seed} --device {selected_device}"
    )

    # Seed policy.
    seed_policy = seed_everything(seed, deterministic=True)

    # Model config hash.
    model_cfg = config["model"]
    task_configs = config.get("tasks", {})
    model_config_hash = compute_model_config_hash(
        backbone=model_cfg["backbone"],
        embedding_dim=model_cfg["embedding_dim"],
        projection_dim=model_cfg["projection_dim"],
        use_gla=model_cfg.get("use_gla", False),
        dropout=model_cfg.get("dropout", 0.1),
        task_configs=task_configs,
    )

    # 4. Build the manifest (status=running) and persist at run start.
    manifest = RunManifest(
        run_id=run_id,
        stage=config.get("project", {}).get("stage", "stage_4a7_synthetic"),
        mode=config.get("project", {}).get("mode", "smoke"),
        status="running",
        command=command,
        created_at=_utcnow(),
        started_at=_utcnow(),
        seed=seed,
        device=selected_device,
        cuda_available=device_caps.cuda_available,
        gpu_name=device_caps.gpu_name,
        gpu_vram_gb=device_caps.gpu_vram_gb,
        amp_requested=device_caps.amp_requested,
        amp_enabled=device_caps.amp_enabled,
        amp_reason=device_caps.amp_reason,
        python_version=env_info["python_version"],
        torch_version=env_info["torch_version"],
        torchvision_version=env_info.get("torchvision_version", "not_installed"),
        numpy_version=env_info.get("numpy_version", "not_installed"),
        platform=env_info["platform"],
        git_commit_hash=env_info.get("git_commit_hash", "unknown"),
        git_dirty_state=env_info.get("git_dirty_state", False),
        resolved_config_path=str(run_dir / "resolved_config.yaml"),
        dataset_type="synthetic",
        model_name="MEMRepresentationModel",
        backbone_name=model_cfg["backbone"],
        gla_enabled=model_cfg.get("use_gla", False),
        supcon_enabled=config.get("supcon", {}).get("enabled", False),
        task_configuration=task_configs,
        sampler_configuration={
            "type": "group_aware",
            "group_key": "parent_image_id",
            "seed": seed,
        },
        optimizer_configuration={
            "name": "AdamW",
            "learning_rate": config["training"]["learning_rate"],
            "weight_decay": config["training"].get("weight_decay", 1e-4),
        },
        scheduler_configuration={
            "name": "LambdaLR",
            "warmup_epochs": config["training"].get("warmup_epochs", 1),
        },
        research_only=True,
        clinical_claim_boundary=(
            "No clinical claims. Synthetic data only; no diagnostic, "
            "MRD, mutation, or clonal-lineage claims."
        ),
        warnings=[overwrite_note] if overwrite_note else [],
        degraded_modes=(
            ["cpu_only"] if selected_device == "cpu" and not device_caps.cuda_available
            else []
        ),
    )
    manifest.save(run_dir / "run_manifest.json")

    warnings_logger: List[str] = list(manifest.warnings)
    events: List[Dict[str, Any]] = []

    try:
        # Create directory structure.
        for subdir in (
            "logs", "metrics", "checkpoints", "embeddings",
            "calibration", "figures", "tables", "reports",
        ):
            (run_dir / subdir).mkdir(parents=True, exist_ok=True)

        # Persist resolved config + hash.
        resolved_config_path = run_dir / "resolved_config.yaml"
        resolved_config_text = yaml.dump(config, default_flow_style=False, sort_keys=False)
        resolved_config_path.write_text(resolved_config_text, encoding="utf-8")
        resolved_config_hash = compute_file_hash(resolved_config_path)
        manifest.resolved_config_hash = resolved_config_hash

        # Persist environment + dependency versions.
        (run_dir / "environment.txt").write_text(
            json.dumps(env_info, indent=2, default=str), encoding="utf-8"
        )
        dep_versions = get_dependency_versions()
        safe_save_json(dep_versions, run_dir / "dependency_versions.json")

        # 5. Generate deterministic synthetic train/val/test records.
        data_cfg = config["data"]
        records = generate_synthetic_dataset(
            num_samples=data_cfg["num_samples"],
            num_classes=data_cfg["num_classes"],
            image_size=data_cfg["image_size"],
            seed=seed,
            missing_label_ratio=data_cfg.get("missing_label_ratio", 0.1),
        )
        records = assign_splits(
            records,
            train_ratio=data_cfg.get("train_ratio", 0.7),
            val_ratio=data_cfg.get("val_ratio", 0.15),
            test_ratio=data_cfg.get("test_ratio", 0.15),
            seed=seed,
        )

        # 6. Dataset fingerprint + split lock.
        fingerprint = compute_synthetic_fingerprint(records)
        safe_save_json(fingerprint, run_dir / "dataset_fingerprint.json")
        manifest.dataset_fingerprint_hash = fingerprint["sha256"]
        manifest.dataset_summary = {
            "record_count": fingerprint["record_count"],
            "split_counts": fingerprint["split_counts"],
            "synthetic": True,
        }

        split_lock = build_synthetic_split_lock(
            records, fingerprint, seed, manifest_hash=resolved_config_hash
        )
        split_lock.save(run_dir / "split_lock.json")
        manifest.split_lock_path = str(run_dir / "split_lock.json")
        manifest.split_lock_hash = split_lock.split_hash

        # Build train/val/test datasets (test is held out, never used for fitting).
        train_dataset = SyntheticCellDataset(
            num_samples=data_cfg["num_samples"],
            num_classes=data_cfg["num_classes"],
            image_size=data_cfg["image_size"],
            seed=seed,
            split="train",
            missing_label_ratio=data_cfg.get("missing_label_ratio", 0.1),
        )
        val_dataset = SyntheticCellDataset(
            num_samples=data_cfg["num_samples"],
            num_classes=data_cfg["num_classes"],
            image_size=data_cfg["image_size"],
            seed=seed,
            split="val",
            missing_label_ratio=data_cfg.get("missing_label_ratio", 0.1),
        )
        # Test dataset is created ONLY to confirm the split exists and is
        # held out. It is never passed to the trainer or calibrator.
        test_dataset = SyntheticCellDataset(
            num_samples=data_cfg["num_samples"],
            num_classes=data_cfg["num_classes"],
            image_size=data_cfg["image_size"],
            seed=seed,
            split="test",
            missing_label_ratio=data_cfg.get("missing_label_ratio", 0.1),
        )
        manifest.dataset_summary["test_split_held_out"] = True
        manifest.dataset_summary["test_samples"] = len(test_dataset)

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=True,
            collate_fn=safe_collate,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            collate_fn=safe_collate,
        )

        # 7. Build the model.
        model = MEMRepresentationModel(
            backbone_name=model_cfg["backbone"],
            embedding_dim=model_cfg["embedding_dim"],
            projection_dim=model_cfg["projection_dim"],
            use_gla=model_cfg.get("use_gla", False),
            task_configs=task_configs,
            dropout=model_cfg.get("dropout", 0.1),
            pretrained=False,
        )
        model_info = model.get_model_info()

        # 8. Train (train + validation only; no test access).
        supcon_cfg = config.get("supcon", {})
        trainer_config = TrainerConfig(
            epochs=config["training"]["epochs"],
            batch_size=config["training"]["batch_size"],
            learning_rate=config["training"]["learning_rate"],
            weight_decay=config["training"].get("weight_decay", 1e-4),
            warmup_epochs=config["training"].get("warmup_epochs", 1),
            patience=config["training"].get("patience", 3),
            grad_clip=config["training"].get("grad_clip", 1.0),
            device=selected_device,
            amp=config["training"].get("amp", False),
            seed=seed,
            checkpoint_dir=str(run_dir / "checkpoints"),
            log_dir=str(run_dir / "logs"),
            run_id=run_id,
            model_config_hash=model_config_hash,
            split_lock_hash=split_lock.split_hash,
            supcon_enabled=bool(supcon_cfg.get("enabled", False)),
            supcon_temperature=supcon_cfg.get("temperature", 0.07),
            supcon_label_source=supcon_cfg.get("label_source", "disease"),
            task_configs={
                name: cfg for name, cfg in task_configs.items()
                if cfg.get("enabled", False)
            },
        )
        trainer = Trainer(model, train_loader, val_loader, trainer_config)
        train_results = trainer.train()

        # Record model metadata into the manifest.
        manifest.model_metadata = {
            "embedding_dim": model_cfg["embedding_dim"],
            "projection_dim": model_cfg["projection_dim"],
            "total_parameters": model_info.get("total_parameters"),
            "trainable_parameters": model_info.get("trainable_parameters"),
            "epochs_completed": train_results.get("epochs_completed"),
            "best_val_loss": train_results.get("best_val_loss"),
            "train_loss": train_results.get("train_loss"),
            "early_stopped": train_results.get("early_stopped"),
            "metric_label": METRIC_LABEL,
        }
        manifest.optimizer_configuration = {
            "name": "AdamW",
            "learning_rate": config["training"]["learning_rate"],
            "weight_decay": config["training"].get("weight_decay", 1e-4),
        }
        manifest.scheduler_configuration = {
            "name": "LambdaLR",
            "warmup_epochs": config["training"].get("warmup_epochs", 1),
        }

        # 9. Checkpoint hashes (best + last).
        ckpt_manager = CheckpointManager(run_dir / "checkpoints", run_id=run_id)
        checkpoint_paths: Dict[str, str] = {}
        checkpoint_hashes: Dict[str, str] = {}
        for kind in ("best", "last"):
            ckpt_file = run_dir / "checkpoints" / f"{kind}_checkpoint.pt"
            if ckpt_file.exists():
                checkpoint_paths[kind] = str(ckpt_file.relative_to(run_dir))
                checkpoint_hashes[kind] = compute_sha256(ckpt_file)
        manifest.checkpoint_paths = checkpoint_paths
        manifest.checkpoint_hashes = checkpoint_hashes
        best_checkpoint_hash = checkpoint_hashes.get("best", "")

        # 10. Extract validation embeddings (with provenance).
        embedding_records = extract_validation_embeddings(
            model=model,
            val_loader=val_loader,
            run_id=run_id,
            model_checkpoint_hash=best_checkpoint_hash,
            model_config_hash=model_config_hash,
            split_lock_hash=split_lock.split_hash,
            device=selected_device,
        )
        embedding_info = save_embeddings(
            embedding_records, run_dir / "embeddings", run_id
        )
        manifest.embedding_paths = {
            "validation_embeddings": "embeddings/validation_embeddings.npz",
            "validation_embeddings_jsonl": "embeddings/validation_embeddings.jsonl",
            "embedding_schema": "embeddings/embedding_schema.json",
            "embedding_summary": "embeddings/embedding_summary.json",
        }

        # 11. Fit calibration on validation logits/labels only.
        calibration_result = fit_calibration(
            model=model,
            val_loader=val_loader,
            task_configs={k: v for k, v in task_configs.items() if v.get("enabled", False)},
            calibration_dir=run_dir / "calibration",
            run_id=run_id,
        )
        manifest.calibration_path = "calibration/calibration_provenance.json"

        # 12. Generate metrics.
        metrics_info = generate_metrics(
            train_results, calibration_result.get("metrics", {}), run_dir / "metrics"
        )

        # 13. Generate figures.
        figures_info = generate_figures(
            train_results.get("history", []),
            calibration_result.get("reliability", {}),
            run_dir / "figures",
        )

        # 14. Generate tables.
        tables_info = generate_tables(
            manifest, model_info, task_configs, manifest.dataset_summary,
            run_dir / "tables",
        )

        # 15. Persist warnings.
        train_warnings = train_results.get("warnings", [])
        all_warnings = list(manifest.warnings) + list(train_warnings)
        if not all_warnings:
            all_warnings = ["No warnings."]
        safe_save_json(
            {"warnings": all_warnings, "metric_label": METRIC_LABEL},
            run_dir / "warnings.json",
        )
        manifest.warnings = all_warnings

        # 16. Build the report (Markdown + HTML).
        report_builder = ReportBuilder(run_dir, manifest)
        report_md = report_builder.build_markdown_report()
        (run_dir / "reports" / "synthetic_runtime_report.md").write_text(
            report_md, encoding="utf-8"
        )
        report_html = report_builder.build_html_report()
        (run_dir / "reports" / "synthetic_runtime_report.html").write_text(
            report_html, encoding="utf-8"
        )

        # 17. Claim lint the generated report.
        claim_result = report_builder.run_claim_lint([
            run_dir / "reports" / "synthetic_runtime_report.md",
            run_dir / "reports" / "synthetic_runtime_report.html",
        ])
        safe_save_json(claim_result, run_dir / "reports" / "claim_lint_report.json")
        if not claim_result.get("passed", False):
            raise RuntimeError(
                "Claim lint failed on the generated report: "
                + "; ".join(
                    f"{v['term']} ({v['file']}:{v['line']})"
                    for v in claim_result.get("violations", [])
                )
            )

        # 18. Finalize the manifest (immutable hash) BEFORE the
        # artifact inventory records the manifest's file hash. The
        # inventory and the release gate must both verify the
        # finalized, tamper-evident manifest, so finalization has to
        # happen first. All manifest fields are already populated by
        # this point (paths, hashes, metadata, warnings).
        manifest.status = "completed"
        manifest.completed_at = _utcnow()
        manifest.acceptance_status = "PASS_WITH_DOCUMENTED_LIMITATIONS"
        manifest.finalize()
        manifest.save(run_dir / "run_manifest.json")

        # 19. Artifact inventory (hash-verified).
        inventory = ArtifactInventory(
            run_dir, run_id=run_id, config_hash=resolved_config_hash
        )
        required_artifacts = _collect_required_artifacts(run_dir)
        for rel_path, artifact_type, producer in required_artifacts:
            full = run_dir / rel_path
            if full.exists():
                inventory.add_artifact(
                    rel_path,
                    artifact_type=artifact_type,
                    producing_module=producer,
                    required=True,
                )
        inventory.save(run_dir / "artifact_inventory.json")

        # 20. Artifact integrity validation.
        integrity = inventory.verify_integrity()
        safe_save_json(
            {
                "integrity": integrity,
                "metric_label": METRIC_LABEL,
                "run_id": run_id,
            },
            run_dir / "reports" / "artifact_integrity_report.json",
        )
        if not integrity["all_passed"]:
            raise RuntimeError(
                "Artifact integrity validation failed: "
                + "; ".join(integrity["errors"][:5])
            )

        # 21. Release gate.
        gate_report = ReleaseGateVerifier(run_dir).verify()
        gate_report["timestamp"] = _utcnow()
        safe_save_json(gate_report, run_dir / "reports" / "release_gate_report.json")

        # 22. Acceptance status.
        acceptance = {
            "status": gate_report["status"],
            "reason": (
                "Synthetic data only; no real medical data, no GPU, no network, "
                "and no clinical claims."
            ),
            "metric_label": METRIC_LABEL,
            "run_id": run_id,
            "timestamp": _utcnow(),
            "release_gate": gate_report["status"],
            "errors": gate_report.get("errors", []),
            "warnings": gate_report.get("warnings", []),
        }
        safe_save_json(acceptance, run_dir / "acceptance_status.json")

        # 23. Console summary log.
        console_lines = [
            "MEM Synthetic Run — Console Summary",
            "=" * 40,
            f"Run ID: {run_id}",
            f"Status: {manifest.status}",
            f"Acceptance: {manifest.acceptance_status}",
            f"Release gate: {gate_report['status']}",
            f"Device: {selected_device}",
            f"Epochs completed: {train_results.get('epochs_completed')}",
            f"Best val loss: {train_results.get('best_val_loss')}",
            f"Metric label: {METRIC_LABEL}",
            "",
            SYNTHETIC_DISCLAIMER,
        ]
        write_console_summary(run_dir / "logs" / "console_summary.txt", console_lines)

        events.append({"event": "run_completed", "run_id": run_id,
                        "status": manifest.status})
        return run_dir

    except Exception as exc:
        # Failure-safe: retain a failure record, mark manifest failed,
        # and do NOT present the run as accepted.
        manifest.status = "failed"
        manifest.completed_at = _utcnow()
        manifest.failure_reason = f"{type(exc).__name__}: {exc}"
        manifest.acceptance_status = "FAILED"
        manifest.save(run_dir / "run_manifest.json")

        failure_dir = run_dir / "failures"
        failure_dir.mkdir(parents=True, exist_ok=True)
        failure_record = {
            "run_id": run_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "timestamp": _utcnow(),
            "metric_label": METRIC_LABEL,
            "status": "failed",
        }
        safe_save_json(failure_record, failure_dir / "failure.json")

        # Write a failure release-gate report so the run is not accepted.
        gate_report = {
            "run_dir": str(run_dir),
            "status": "BLOCKED",
            "errors": [f"Run failed: {type(exc).__name__}: {exc}"],
            "warnings": [],
            "checks": {},
            "timestamp": _utcnow(),
        }
        reports_dir = run_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        safe_save_json(gate_report, reports_dir / "release_gate_report.json")
        safe_save_json(
            {
                "status": "FAILED",
                "reason": f"Run failed: {exc}",
                "run_id": run_id,
                "timestamp": _utcnow(),
            },
            run_dir / "acceptance_status.json",
        )
        print(f"Synthetic run FAILED: {exc}", file=sys.stderr)
        raise


def _collect_required_artifacts(run_dir: Path) -> List[tuple]:
    """Collect (relative_path, artifact_type, producing_module) for required artifacts."""
    required = [
        ("run_manifest.json", "manifest", "mem.governance.run_manifest"),
        ("resolved_config.yaml", "config", "mem.cli.synthetic"),
        ("environment.txt", "environment", "mem.governance.run_manifest"),
        ("dependency_versions.json", "dependency_versions", "mem.cli.synthetic"),
        ("dataset_fingerprint.json", "dataset_fingerprint", "mem.cli.synthetic"),
        ("split_lock.json", "split_lock", "mem.governance.split_lock"),
        ("warnings.json", "warnings", "mem.cli.synthetic"),
        ("acceptance_status.json", "acceptance_status", "mem.cli.synthetic"),
        ("logs/training.jsonl", "training_log", "mem.training.logging"),
        ("logs/events.jsonl", "event_log", "mem.training.logging"),
        ("logs/console_summary.txt", "console_summary", "mem.training.logging"),
        ("metrics/train_metrics.json", "metrics", "mem.cli.synthetic"),
        ("metrics/validation_metrics.json", "metrics", "mem.cli.synthetic"),
        ("metrics/metrics_history.csv", "metrics", "mem.cli.synthetic"),
        ("metrics/calibration_metrics.json", "metrics", "mem.cli.synthetic"),
        ("metrics/metrics_summary.md", "metrics", "mem.cli.synthetic"),
        ("checkpoints/best_checkpoint.pt", "checkpoint", "mem.training.checkpointing"),
        ("checkpoints/last_checkpoint.pt", "checkpoint", "mem.training.checkpointing"),
        ("checkpoints/best_checkpoint.sha256", "checkpoint_hash", "mem.training.checkpointing"),
        ("checkpoints/last_checkpoint.sha256", "checkpoint_hash", "mem.training.checkpointing"),
        ("checkpoints/checkpoint_metadata.json", "checkpoint_metadata", "mem.training.checkpointing"),
        ("embeddings/validation_embeddings.npz", "embeddings", "mem.cli.synthetic"),
        ("embeddings/validation_embeddings.jsonl", "embeddings", "mem.cli.synthetic"),
        ("embeddings/embedding_summary.json", "embeddings", "mem.cli.synthetic"),
        ("embeddings/embedding_schema.json", "embeddings", "mem.cli.synthetic"),
        ("calibration/calibration_provenance.json", "calibration", "mem.evaluation.calibration"),
        ("calibration/temperature_scaler.json", "calibration", "mem.evaluation.calibration"),
        ("calibration/reliability_data.json", "calibration", "mem.evaluation.calibration"),
        ("figures/loss_curve.png", "figure", "mem.cli.synthetic"),
        ("figures/metric_curve.png", "figure", "mem.cli.synthetic"),
        ("figures/reliability_diagram.png", "figure", "mem.cli.synthetic"),
        ("figures/figure_manifest.json", "figure_manifest", "mem.cli.synthetic"),
        ("tables/run_summary.csv", "table", "mem.cli.synthetic"),
        ("tables/model_summary.csv", "table", "mem.cli.synthetic"),
        ("tables/task_summary.csv", "table", "mem.cli.synthetic"),
        ("tables/table_manifest.json", "table_manifest", "mem.cli.synthetic"),
        ("reports/synthetic_runtime_report.md", "report", "mem.reporting.report_builder"),
        ("reports/synthetic_runtime_report.html", "report", "mem.reporting.report_builder"),
        ("reports/claim_lint_report.json", "claim_lint", "mem.governance.claim_linter"),
        ("reports/artifact_integrity_report.json", "artifact_integrity", "mem.governance.artifact_inventory"),
        ("reports/release_gate_report.json", "release_gate", "mem.reporting.release_gate"),
    ]
    # Only include artifacts that actually exist (placeholders may replace
    # figures, and calibration may be legitimately skipped).
    return [(p, t, m) for (p, t, m) in required if (run_dir / p).exists()]


# ─── Verification & reporting ─────────────────────────────────


def verify_synthetic_run(run_dir: Path) -> Dict[str, Any]:
    """Verify a synthetic run meets release-gate criteria.

    Args:
        run_dir: Path to the run directory.

    Returns:
        Release-gate report dictionary with status
        (PASS / PASS_WITH_DOCUMENTED_LIMITATIONS / BLOCKED).
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return {
            "run_dir": str(run_dir),
            "status": "BLOCKED",
            "errors": [f"Run directory not found: {run_dir}"],
            "warnings": [],
            "checks": {},
            "timestamp": _utcnow(),
        }

    verifier = ReleaseGateVerifier(run_dir)
    report = verifier.verify()
    report["timestamp"] = _utcnow()

    report_path = run_dir / "reports" / "release_gate_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report


def build_synthetic_report(run_dir: Path) -> Dict[str, Any]:
    """Rebuild the synthetic runtime report for an existing run.

    Args:
        run_dir: Path to the run directory.

    Returns:
        Dictionary with rebuild status.
    """
    run_dir = Path(run_dir)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"RunManifest not found in {run_dir}")

    manifest = RunManifest.load(manifest_path)
    report_builder = ReportBuilder(run_dir, manifest)

    report_md = report_builder.build_markdown_report()
    (run_dir / "reports" / "synthetic_runtime_report.md").write_text(
        report_md, encoding="utf-8"
    )
    report_html = report_builder.build_html_report()
    (run_dir / "reports" / "synthetic_runtime_report.html").write_text(
        report_html, encoding="utf-8"
    )

    claim_result = report_builder.run_claim_lint([
        run_dir / "reports" / "synthetic_runtime_report.md",
        run_dir / "reports" / "synthetic_runtime_report.html",
    ])
    safe_save_json(claim_result, run_dir / "reports" / "claim_lint_report.json")

    return {
        "status": "rebuilt",
        "run_id": manifest.run_id,
        "claim_lint_passed": claim_result.get("passed", False),
        "run_dir": str(run_dir),
    }
