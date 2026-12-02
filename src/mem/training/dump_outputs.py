"""Post-hoc dump of logits and embeddings from a finished Layer 05/06 run.

Rebuilds the model exactly from the run's ``run_manifest.json`` config, loads
``best_checkpoint.pt`` with hash verification, and writes, for one permitted
partition (train or val, never test):

* ``outputs_{split}.npz`` with ``logits`` [N, K] (float32), ``embeddings``
  [N, D] (float32), ``labels`` [N] (int64) and ``ids`` [N] (lock record ids);
* ``outputs_{split}.json`` with provenance (checkpoint sha256, lock
  membership hash, class order, git commit of the dumping code).

These feed Layer 07 (post-hoc calibration on val) and Layer 08 (population
analysis on embeddings). The run's own val metrics are recomputed from the
dumped logits and must match ``val_metrics.json``; a mismatch fails closed,
because it would mean the dump is not the model that was reported.

Research Use Only.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

PERMITTED_SPLITS = ("train", "val")


class DumpError(RuntimeError):
    pass


def dump_run_outputs(run_dir: Path, split: str, *, repo_root: Path, batch_size: int = 128) -> Path:
    if split not in PERMITTED_SPLITS:
        raise DumpError(f"split {split!r} not permitted; the test partition is only evaluated once in Layer 11")
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "run_manifest.json").read_text())
    if man.get("status") != "COMPLETED_VAL":
        raise DumpError(f"run status is {man.get('status')!r}, expected COMPLETED_VAL")

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from mem.data.locked_image_dataset import CachedArrayDataset, LockedImageDataset, collate, gpu_batch_transform
    from mem.detection.membership_lock import MembershipLock
    from mem.detection.train_run import _git_commit, sha256_file
    from mem.models.wrapper import MEMRepresentationModel
    from mem.training.cell_classifier_run import _transforms, classification_report
    from mem.training.checkpointing import CheckpointManager

    cfg = man["config"]
    lock = MembershipLock.load(Path(cfg["lock_path"]))
    lock.verify(require_approval=True)
    if lock.membership_hash != man["data"]["membership_hash"]:
        raise DumpError("lock membership hash differs from the one the run was trained on")
    mapping = json.loads((run_dir / "label_mapping.json").read_text())["mapping"]
    names = sorted(mapping, key=mapping.get)

    if cfg.get("cache_dir"):
        cp = Path(cfg["cache_dir"]) / f"{lock.membership_hash[:12]}_{split}_{cfg['image_size']}.npy"
        if not cp.exists():
            raise DumpError(f"cache {cp} missing; rebuild it with the run's cache settings first")
        ds = CachedArrayDataset(cp, lock.ids(split))
        ids = list(ds.ids)
    else:
        _, ev_t = _transforms(cfg["image_size"])
        ds = LockedImageDataset(lock, split, Path(cfg["data_root"]), mapping, transform=ev_t)
        ids = list(lock.ids(split))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=cfg.get("workers", 2), collate_fn=collate)

    tasks = {"cell_type": {"enabled": True, "type": "multiclass", "num_classes": len(names), "loss_weight": 1.0}}
    model = MEMRepresentationModel(backbone_name=cfg["backbone"], embedding_dim=cfg["embedding_dim"],
                                   projection_dim=cfg["projection_dim"], task_configs=tasks,
                                   use_gla=cfg["use_gla"], pretrained=False)
    if hasattr(model, "materialize"):
        model.materialize()
    best = run_dir / "checkpoints" / "best_checkpoint.pt"
    CheckpointManager(run_dir / "checkpoints", run_id=cfg["run_id"]).load(best, model, verify=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    amp = bool(cfg.get("amp")) and device.type == "cuda"

    logits, embs, labels = [], [], []
    with torch.no_grad():
        for b in dl:
            xb = b["images"].to(device)
            if cfg.get("cache_dir"):
                xb = gpu_batch_transform(xb, train=False)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(xb)
            logits.append(out.logits["cell_type"].float().cpu())
            embs.append(out.embeddings.float().cpu())
            labels.append(b["labels"]["cell_type"].cpu())
    L = torch.cat(logits).numpy().astype(np.float32)
    E = torch.cat(embs).numpy().astype(np.float32)
    Y = torch.cat(labels).numpy().astype(np.int64)
    if len(ids) != len(Y):
        raise DumpError(f"id count {len(ids)} != output count {len(Y)}")

    check: Dict[str, Any] = {}
    if split == "val":
        keep = ~np.isin(Y, [mapping[n] for n in cfg.get("exclude_labels", [])])
        rep = classification_report(Y[keep].tolist(), L[keep].argmax(1).tolist(), names)
        reported = json.loads((run_dir / "val_metrics.json").read_text())
        # AMP nondeterminism can flip a handful of near-tie argmaxes; allow at most 0.1% of n.
        diff = abs(rep["accuracy"] - reported["accuracy"]) * rep["n"]
        check = {"recomputed_accuracy": rep["accuracy"], "reported_accuracy": reported["accuracy"],
                 "abs_count_difference": diff}
        if diff > max(1.0, 0.001 * rep["n"]):
            raise DumpError(f"dumped logits do not reproduce reported val accuracy: {check}")

    out = run_dir / f"outputs_{split}.npz"
    np.savez_compressed(out, logits=L, embeddings=E, labels=Y, ids=np.array(ids))
    meta = {"run_id": cfg["run_id"], "split": split, "n": int(len(Y)), "class_order": names,
            "embedding_dim": int(E.shape[1]), "checkpoint_sha256": sha256_file(best),
            "membership_hash": lock.membership_hash, "npz_sha256": sha256_file(out),
            "dump_git": _git_commit(repo_root), "created_at": datetime.now(timezone.utc).isoformat(),
            "reproduction_check": check, "exclude_labels": cfg.get("exclude_labels", []), "note": "Research Use Only. Embeddings are model features, not biology."}
    (run_dir / f"outputs_{split}.json").write_text(json.dumps(meta, indent=1))
    return out
