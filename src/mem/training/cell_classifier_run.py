"""Layer 05/06: gated single-cell classifier run on a locked folder-label dataset.

Trains ``MEMRepresentationModel`` (backbone configurable; GLA / SupCon
switches for the Layer 06 ablation ladder) on the locked **train** partition,
selects the checkpoint with the lowest **val** loss, then reports on **val**:
accuracy, balanced accuracy, macro-F1, per-class precision/recall/support and
the confusion matrix. The test partition is never loaded here.

Original class labels are mapped to indices by a versioned mapping (sorted
class names, written to the run directory). Labels are cell *types*; no
disease or malignancy label is attached to any cell.

Research Use Only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from mem.data.locked_image_dataset import (CachedArrayDataset, LockedImageDataset, build_uint8_cache, collate,
                                           gpu_batch_transform)
from mem.detection.membership_lock import MembershipLock
from mem.detection.train_run import DISCLAIMER, _git_commit, environment_fingerprint, sha256_file


@dataclass
class CellRunConfig:
    run_id: str
    lock_path: str
    data_root: str
    runs_root: str
    backbone: str = "resnet50"
    pretrained: bool = True
    use_gla: bool = False
    supcon: bool = False
    supcon_lambda: float = 0.5
    supcon_temperature: float = 0.07
    image_size: int = 224
    epochs: int = 15
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 4
    seed: int = 42
    workers: int = 2
    amp: bool = True
    #: If set, decode each image once into a uint8 cache here and augment on the GPU.
    cache_dir: Optional[str] = None
    embedding_dim: int = 256
    projection_dim: int = 128
    #: Class labels withheld from training AND model selection (Layer 09 target-excluded condition).
    #: The 18-way mapping/head is unchanged so cached labels stay valid; excluded cells are never seen.
    exclude_labels: List[str] = field(default_factory=list)
    #: Colour augmentation on top of the default GPU augmentation (cache path only): "none" | "hed_light".
    stain_aug: str = "none"
    notes: Dict[str, Any] = field(default_factory=dict)

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def _transforms(size: int):
    from torchvision import transforms as T
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # Label-preserving augmentation only: no aggressive crops or deformation.
    train = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.RandomApply([T.RandomRotation(90)], p=0.5),
                       T.ColorJitter(0.1, 0.1, 0.1, 0.02), T.ToTensor(), norm])
    evalt = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    return train, evalt


def classification_report(y_true: List[int], y_pred: List[int], names: List[str]) -> Dict[str, Any]:
    import numpy as np
    k = len(names)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per, f1s, recs = {}, [], []
    for i, n in enumerate(names):
        tp = cm[i, i]
        sup = cm[i].sum()
        pr = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rc = tp / sup if sup else float("nan")
        f1 = 2 * pr * rc / (pr + rc) if sup and (pr + rc) else 0.0
        per[n] = {"precision": float(pr), "recall": float(rc), "f1": float(f1), "support": int(sup)}
        if sup:
            f1s.append(f1)
            recs.append(rc)
    return {"accuracy": float(np.trace(cm) / cm.sum()), "balanced_accuracy": float(np.mean(recs)),
            "macro_f1": float(np.mean(f1s)), "n": int(cm.sum()), "per_class": per,
            "confusion_matrix": cm.tolist(), "class_order": names}


def kept_indices(lock: MembershipLock, split: str, mapping: Dict[str, int], exclude: List[str]) -> List[int]:
    """Row indices of ``lock.ids(split)`` whose label is not in ``exclude`` (fails on unknown labels)."""
    unknown = sorted(set(exclude) - set(mapping))
    if unknown:
        raise ValueError(f"exclude_labels not in lock: {unknown}")
    return [i for i, r in enumerate(lock.ids(split)) if lock.members[r]["label"] not in set(exclude)]


def run_cell_classifier(cfg: CellRunConfig, *, repo_root: Path) -> Path:
    import torch
    from torch.utils.data import DataLoader

    from mem.models.wrapper import MEMRepresentationModel
    from mem.training.checkpointing import CheckpointManager
    from mem.training.trainer import Trainer, TrainerConfig

    run_dir = Path(cfg.runs_root) / cfg.run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; choose a new run_id")
    lock = MembershipLock.load(Path(cfg.lock_path))
    lock.verify(require_approval=True)
    names = sorted({m["label"] for m in lock.members.values()})
    mapping = {n: i for i, n in enumerate(names)}
    run_dir.mkdir(parents=True)
    (run_dir / "label_mapping.json").write_text(json.dumps({"version": 1, "source": "sorted class folder names",
                                                            "mapping": mapping}, indent=1))
    manifest: Dict[str, Any] = {
        "schema_version": 1, "disclaimer": DISCLAIMER, "run_id": cfg.run_id, "status": "STARTED",
        "started_at": datetime.now(timezone.utc).isoformat(), "config": asdict(cfg),
        "config_hash": cfg.config_hash(), "git": _git_commit(repo_root), "environment": environment_fingerprint(),
        "data": {"dataset": lock.dataset_name, "membership_hash": lock.membership_hash, "counts": lock.counts(),
                 "independence_level": lock.method.get("independence_level")},
        "test_evaluated": False,
    }

    def save():
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))

    save()
    try:
        if cfg.cache_dir:
            cdir = Path(cfg.cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            ds = {}
            for sp in ("train", "val"):
                cp = cdir / f"{lock.membership_hash[:12]}_{sp}_{cfg.image_size}.npy"
                if not cp.exists():
                    build_uint8_cache(LockedImageDataset(lock, sp, Path(cfg.data_root), mapping), cp, cfg.image_size)
                ds[sp] = CachedArrayDataset(cp, lock.ids(sp))
            ds_tr, ds_va = ds["train"], ds["val"]
            manifest["data"]["cache"] = "uint8 memmap; hashes verified when the cache was built; GPU augmentation"
        else:
            tr_t, ev_t = _transforms(cfg.image_size)
            ds_tr = LockedImageDataset(lock, "train", Path(cfg.data_root), mapping, transform=tr_t)
            ds_va = LockedImageDataset(lock, "val", Path(cfg.data_root), mapping, transform=ev_t)
        if cfg.exclude_labels:
            from torch.utils.data import Subset
            subsets = []
            for sp, full in (("train", ds_tr), ("val", ds_va)):
                idx = kept_indices(lock, sp, mapping, cfg.exclude_labels)
                subsets.append(Subset(full, idx))
                manifest["data"].setdefault("excluded", {})[sp] = len(lock.ids(sp)) - len(idx)
            ds_tr, ds_va = subsets
            manifest["data"]["exclude_labels"] = list(cfg.exclude_labels)
        g = torch.Generator().manual_seed(cfg.seed)
        dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.workers,
                           collate_fn=collate, generator=g, drop_last=False, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers,
                           collate_fn=collate, pin_memory=True)
        tasks = {"cell_type": {"enabled": True, "type": "multiclass", "num_classes": len(names), "loss_weight": 1.0}}
        model = MEMRepresentationModel(backbone_name=cfg.backbone, embedding_dim=cfg.embedding_dim,
                                       projection_dim=cfg.projection_dim, task_configs=tasks,
                                       use_gla=cfg.use_gla, pretrained=cfg.pretrained)
        tcfg = TrainerConfig(epochs=cfg.epochs, batch_size=cfg.batch_size, learning_rate=cfg.lr,
                             weight_decay=cfg.weight_decay, warmup_epochs=cfg.warmup_epochs, patience=cfg.patience,
                             device="cuda" if torch.cuda.is_available() else "cpu", amp=cfg.amp, seed=cfg.seed,
                             checkpoint_dir=str(run_dir / "checkpoints"), log_dir=str(run_dir / "logs"),
                             run_id=cfg.run_id, model_config_hash=cfg.config_hash(),
                             split_lock_hash=lock.membership_hash, supcon_enabled=cfg.supcon,
                             supcon_temperature=cfg.supcon_temperature, supcon_label_source="cell_type",
                             supcon_lambda=cfg.supcon_lambda, task_configs=tasks,
                             metric_label=f"Real-data run on {lock.dataset_name}; val loss used for selection")
        trainer = Trainer(model, dl_tr, dl_va, tcfg)
        if cfg.cache_dir:
            if cfg.stain_aug == "none":
                trainer.batch_transform = gpu_batch_transform
            else:
                import functools
                trainer.batch_transform = functools.partial(gpu_batch_transform, stain_aug=cfg.stain_aug)
                manifest["data"]["stain_aug"] = cfg.stain_aug
        elif cfg.stain_aug != "none":
            raise ValueError("stain_aug requires cache_dir (GPU augmentation path)")
        manifest["device"] = str(trainer.device)
        manifest["amp_enabled"] = trainer.amp_enabled
        save()
        result = trainer.train()
        manifest["training"] = {k: result[k] for k in ("epochs_completed", "best_val_loss", "best_epoch",
                                                       "early_stopped", "warnings")}
        manifest["history"] = result["history"]
        save()
        best = run_dir / "checkpoints" / "best_checkpoint.pt"
        CheckpointManager(run_dir / "checkpoints", run_id=cfg.run_id).load(best, model, verify=True)
        model.to(trainer.device).eval()
        y_t, y_p = [], []
        with torch.no_grad():
            for b in dl_va:
                with torch.autocast(device_type=trainer.device.type, enabled=trainer.amp_enabled):
                    xb = b["images"].to(trainer.device)
                    if cfg.cache_dir:
                        xb = gpu_batch_transform(xb, train=False)
                    out = model(xb)
                y_p += out.logits["cell_type"].argmax(1).cpu().tolist()
                y_t += b["labels"]["cell_type"].tolist()
        rep = classification_report(y_t, y_p, names)
        rep.update(split="val", checkpoint="best_checkpoint.pt (lowest val loss)",
                   checkpoint_sha256=sha256_file(best))
        (run_dir / "val_metrics.json").write_text(json.dumps(rep, indent=1))
        manifest.update(status="COMPLETED_VAL", finished_at=datetime.now(timezone.utc).isoformat(),
                        val_summary={k: rep[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "n")})
        save()
    except Exception as exc:
        manifest.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        save()
        raise
    return run_dir
