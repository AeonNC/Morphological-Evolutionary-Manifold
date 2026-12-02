"""Layer 11: one-time, logged evaluation of a Layer 05/06 classifier on the locked TEST partition.

Gates (all checked before any test image is read):
* run status COMPLETED_VAL, test not evaluated before, non-empty reason and requester;
* lock approved and identical to the one the run was trained on;
* best checkpoint hash equal to the hash recorded with the val metrics;
* access is logged (append-only) BEFORE evaluation starts, so a crash still
  counts as an access.

Preprocessing is identical to val: a uint8 cache of the test partition is
built with the same image size, then the same GPU eval transform is applied.
If a Layer 07 calibration file is given, its val-fitted temperature is applied
unchanged (never refitted on test). Research Use Only.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class TestAccessError(RuntimeError):
    pass



# Default kept for the MLL23 ladder runs; other datasets must set `test_note` in their config
# (2026-11-18 erratum: the C-NMC run inherited this MLL23 text).
DEFAULT_TEST_NOTE = ("Research Use Only. Image-level test split of MLL23 (no patient ids); "
                     "internal held-out test, not external validation.")


def test_note(cfg: Dict[str, Any]) -> str:
    """Provenance note for test_metrics.json: explicit `test_note`, the MLL23 default only when the
    run's data root is MLL23, otherwise a neutral note naming the data root and lock."""
    if cfg.get("test_note"):
        return str(cfg["test_note"])
    if "mll23" in str(cfg.get("data_root", "")).lower():
        return DEFAULT_TEST_NOTE
    return (f"Research Use Only. Held-out test partition of {Path(str(cfg.get('data_root', 'UNKNOWN'))).name} "
            f"(lock {Path(str(cfg.get('lock_path', 'UNKNOWN'))).name}); internal held-out test, not external validation.")

def _gates(run_dir: Path, reason: str, requested_by: str) -> Dict[str, Any]:
    man_p = run_dir / "run_manifest.json"
    man = json.loads(man_p.read_text())
    if man.get("status") != "COMPLETED_VAL":
        raise TestAccessError(f"run status {man.get('status')!r}; test needs a completed, validated run")
    if man.get("test_evaluated"):
        raise TestAccessError("test partition already evaluated for this run; refusing repeat access")
    if not reason.strip() or not requested_by.strip():
        raise ValueError("reason and requested_by are required")
    return man


def evaluate_classifier_test_once(run_dir: Path, *, reason: str, requested_by: str, work_dir: Path,
                                  calibration_json: Optional[Path] = None, n_boot: int = 2000) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    man = _gates(run_dir, reason, requested_by)

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from mem.data.locked_image_dataset import (CachedArrayDataset, LockedImageDataset, build_uint8_cache, collate,
                                               gpu_batch_transform)
    from mem.detection.membership_lock import MembershipLock
    from mem.detection.train_run import _git_commit, sha256_file
    from mem.evaluation.bootstrap import bootstrap
    from mem.evaluation.calibration_protocol import calibration_metrics
    from mem.models.wrapper import MEMRepresentationModel
    from mem.training.cell_classifier_run import classification_report
    from mem.training.checkpointing import CheckpointManager

    cfg = man["config"]
    lock = MembershipLock.load(Path(cfg["lock_path"]))
    lock.verify(require_approval=True)
    if lock.membership_hash != man["data"]["membership_hash"]:
        raise TestAccessError("lock changed since training; refusing test evaluation")
    best = run_dir / "checkpoints" / "best_checkpoint.pt"
    val = json.loads((run_dir / "val_metrics.json").read_text())
    ck = sha256_file(best)
    if ck != val["checkpoint_sha256"]:
        raise TestAccessError("best checkpoint changed after validation; refusing test evaluation")
    temperature = None
    if calibration_json is not None:
        cal = json.loads(Path(calibration_json).read_text())
        if cal.get("run_id") != cfg["run_id"]:
            raise TestAccessError("calibration file belongs to another run")
        temperature = float(cal["temperature"])

    entry = {"at": datetime.now(timezone.utc).isoformat(), "requested_by": requested_by, "reason": reason,
             "checkpoint_sha256": ck, "code": _git_commit(Path(__file__).resolve().parents[3])}
    with open(run_dir / "test_access_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")

    mapping = json.loads((run_dir / "label_mapping.json").read_text())["mapping"]
    names = sorted(mapping, key=mapping.get)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cp = work_dir / f"{lock.membership_hash[:12]}_test_{cfg['image_size']}.npy"
    if not cp.exists():
        build_uint8_cache(LockedImageDataset(lock, "test", Path(cfg["data_root"]), mapping), cp, cfg["image_size"])
    ds = CachedArrayDataset(cp, lock.ids("test"))
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=cfg.get("workers", 1), collate_fn=collate)

    tasks = {"cell_type": {"enabled": True, "type": "multiclass", "num_classes": len(names), "loss_weight": 1.0}}
    model = MEMRepresentationModel(backbone_name=cfg["backbone"], embedding_dim=cfg["embedding_dim"],
                                   projection_dim=cfg["projection_dim"], task_configs=tasks,
                                   use_gla=cfg["use_gla"], pretrained=False)
    if hasattr(model, "materialize"):
        model.materialize()
    CheckpointManager(run_dir / "checkpoints", run_id=cfg["run_id"]).load(best, model, verify=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    amp = bool(cfg.get("amp")) and device.type == "cuda"
    logits, labels = [], []
    with torch.no_grad():
        for b in dl:
            xb = gpu_batch_transform(b["images"].to(device), train=False)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(xb)
            logits.append(out.logits["cell_type"].float().cpu())
            labels.append(b["labels"]["cell_type"].cpu())
    L = torch.cat(logits).numpy().astype(np.float64)
    Y = torch.cat(labels).numpy().astype(np.int64)
    excl = [mapping[n] for n in cfg.get("exclude_labels", [])]
    keep = ~np.isin(Y, excl)
    rep = classification_report(Y[keep].tolist(), L[keep].argmax(1).tolist(), names)
    ci = bootstrap(Y[keep], {"model": L[keep].argmax(1)}, len(names), n_boot=n_boot, seed=42)["models"]["model"]
    res: Dict[str, Any] = {"split": "test", "run_id": cfg["run_id"], "checkpoint_sha256": ck, **rep,
                           "bootstrap_ci95_image_level": ci, "access": entry,
                           "note": test_note(cfg)}
    if temperature is not None:
        res["calibration"] = {"temperature_from_val": temperature,
                              "uncalibrated": calibration_metrics(L[keep], Y[keep], 1.0),
                              "calibrated": calibration_metrics(L[keep], Y[keep], temperature)}
    np.savez_compressed(run_dir / "outputs_test.npz", logits=L.astype(np.float32), labels=Y,
                        ids=np.array(lock.ids("test")))
    (run_dir / "test_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    man.update(test_evaluated=True, test_evaluated_at=entry["at"],
               test_summary={k: rep[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "n")})
    tmp = run_dir / "run_manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=1, default=str))
    tmp.replace(run_dir / "run_manifest.json")
    return res
