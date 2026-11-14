"""Gated, resumable YOLO detector training run with a run manifest.

Order of operations (fail closed at each step):
  1. Verify the membership lock (hash + recorded human approval) and the
     source-registry approval.
  2. Run ``require_training_gate`` with the *lock's* train membership.
  3. Materialise train/val only (no test) from the archive via the lock.
  4. Record pretrained-weights provenance (path, SHA-256, declared source).
  5. Train with Ultralytics; Ultralytics selects ``best.pt`` on val fitness.
  6. Validate ``best.pt`` on val with the Ultralytics evaluator
     (COCO-style mAP@0.5:0.95 and mAP@0.5) and write metrics.
  7. Finalise ``run_manifest.json`` (no self-hash; hashes of other files).

Test evaluation is a separate call (:func:`evaluate_test_once`) that refuses
to run twice for the same run and appends to ``test_access_log.jsonl``.

``yolo_factory`` is injectable so the gating/bookkeeping logic is testable
without Ultralytics or a GPU. Research Use Only: WBC/RBC/platelet boxes are
cell-type localisation, not disease interpretation.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from mem.detection.membership_lock import MembershipLock, MembershipLockError
from mem.detection.training_gate import require_training_gate
from mem.detection.yolo_dataset import materialise_yolo_dataset

DISCLAIMER = (
    "Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, "
    "molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable "
    "residual disease reporting."
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(repo: Path) -> Dict[str, Optional[str]]:
    def run(*args):
        try:
            p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20)
            return p.stdout.strip() if p.returncode == 0 else None
        except Exception:
            return None
    status = run("status", "--porcelain")  # "" when clean, None when git unavailable
    return {"commit": run("rev-parse", "HEAD") or None, "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": None if status is None else bool(status)}


def environment_fingerprint() -> Dict[str, Any]:
    env: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("torch", "torchvision", "ultralytics", "numpy", "PIL"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        env["cuda_version"] = torch.version.cuda
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        env["cuda_available"] = None
        env["gpus"] = None
    return env


@dataclass
class DetectorRunConfig:
    run_id: str
    lock_path: str
    archive_path: str
    source_registry_path: str
    weights_path: str
    weights_declared_source: str
    work_dir: str  # runtime-local, e.g. /content/mem_work
    runs_root: str  # persistent, e.g. Drive
    model_requested: str = "yolo11s"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    patience: int = 30
    seed: int = 42
    workers: int = 2
    device: Optional[str] = None  # None lets Ultralytics choose; recorded as used
    extra_train_args: Dict[str, Any] = field(default_factory=dict)
    #: How the archive was obtained when it is not the lock's original file
    #: (per-image hashes are still verified against the lock on materialisation).
    archive_note: str = "original archive"

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def _load_source_approval(path: Path) -> Dict[str, Any]:
    reg = json.loads(Path(path).read_text())
    ok = (reg.get("approval_status") == "APPROVED" and reg.get("approved_by")
          and reg.get("license_evidence"))
    return {"approved": bool(ok), "record": reg}


def _ultralytics_factory(weights: str):
    from ultralytics import YOLO  # lazy: optional heavy dependency
    return YOLO(weights)


def _metrics_dict(m) -> Dict[str, Any]:
    box = m.box
    names = getattr(m, "names", {}) or {}
    per_class = {}
    maps = getattr(box, "maps", None)
    if maps is not None:
        for i, v in enumerate(list(maps)):
            per_class[names.get(i, str(i))] = {"map50_95": float(v)}
    return {
        "evaluator": "ultralytics DetMetrics (COCO-style mAP@0.5:0.95, mAP@0.5)",
        "map50_95": float(box.map), "map50": float(box.map50), "map75": float(box.map75),
        "precision": float(box.mp), "recall": float(box.mr),
        "per_class": per_class,
    }


def run_training(cfg: DetectorRunConfig, *, repo_root: Path,
                 yolo_factory: Callable[[str], Any] = _ultralytics_factory) -> Path:
    """Run a gated training. Returns the persistent run directory."""
    run_dir = Path(cfg.runs_root) / cfg.run_id
    if run_dir.exists():
        raise FileExistsError(f"Run directory exists: {run_dir}. Use resume_training() or a new run_id.")
    lock = MembershipLock.load(Path(cfg.lock_path))
    lock.verify(require_approval=True)
    src = _load_source_approval(Path(cfg.source_registry_path))
    train_ids = lock.ids("train")
    require_training_gate(
        train_ids, locked_train_member_ids=train_ids,
        source_registry_approved=src["approved"],
        duplicate_review_completed=bool(lock.method.get("adjudication")),
        split_lock_present=True,
    )
    run_dir.mkdir(parents=True)
    manifest: Dict[str, Any] = {
        "schema_version": 1, "disclaimer": DISCLAIMER, "run_id": cfg.run_id,
        "layer": "03_detector_baseline", "status": "STARTED", "started_at": _now(),
        "config": asdict(cfg), "config_hash": cfg.config_hash(),
        "git": _git_commit(repo_root), "environment": environment_fingerprint(),
        "data": {"membership_hash": lock.membership_hash, "archive_sha256": lock.archive_sha256,
                 "archive_sha256_actual": sha256_file(Path(cfg.archive_path)),
                 "archive_note": cfg.archive_note,
                 "counts": lock.counts(), "independence_level": lock.method.get("independence_level"),
                 "source_registry": src["record"].get("dataset_name")},
        "test_evaluated": False,
    }
    _write_manifest(run_dir, manifest)
    try:
        data_dir = Path(cfg.work_dir) / f"{cfg.run_id}_data"
        mat = materialise_yolo_dataset(lock, Path(cfg.archive_path), data_dir, include_test=False)
        manifest["data"]["materialised"] = mat
        w = Path(cfg.weights_path)
        manifest["weights"] = {"path": str(w), "sha256": sha256_file(w), "declared_source": cfg.weights_declared_source,
                               "model_requested": cfg.model_requested,
                               "trust": "hash recorded at first acquisition (no prior approved hash)"}
        _write_manifest(run_dir, manifest)
        model = yolo_factory(str(w))
        model.train(data=str(data_dir / "data.yaml"), epochs=cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch,
                    patience=cfg.patience, seed=cfg.seed, deterministic=True, workers=cfg.workers,
                    device=cfg.device, project=str(run_dir), name="train", exist_ok=False,
                    **cfg.extra_train_args)
        _finish(run_dir, manifest, data_dir, cfg, yolo_factory)
    except Exception as exc:
        manifest.update(status="FAILED", failed_at=_now(), error=f"{type(exc).__name__}: {exc}")
        _write_manifest(run_dir, manifest)
        raise
    return run_dir


def resume_training(run_dir: Path, *, repo_root: Path,
                    yolo_factory: Callable[[str], Any] = _ultralytics_factory) -> Path:
    """Resume an interrupted run from ``train/weights/last.pt`` after re-verifying the lock."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    cfg = DetectorRunConfig(**manifest["config"])
    lock = MembershipLock.load(Path(cfg.lock_path))
    lock.verify(require_approval=True)
    if lock.membership_hash != manifest["data"]["membership_hash"]:
        raise MembershipLockError("Lock changed since this run started; refusing to resume")
    last = run_dir / "train" / "weights" / "last.pt"
    if not last.exists():
        raise FileNotFoundError(f"No checkpoint to resume: {last}")
    data_dir = Path(cfg.work_dir) / f"{cfg.run_id}_data"
    if not (data_dir / "data.yaml").exists():  # runtime was reset: rebuild from the lock
        materialise_yolo_dataset(lock, Path(cfg.archive_path), data_dir, include_test=False)
    manifest.setdefault("resumes", []).append({"at": _now(), "from": str(last), "sha256": sha256_file(last),
                                               "git": _git_commit(repo_root)})
    manifest["status"] = "RESUMED"
    _write_manifest(run_dir, manifest)
    try:
        yolo_factory(str(last)).train(resume=True)
        _finish(run_dir, manifest, data_dir, cfg, yolo_factory)
    except Exception as exc:
        manifest.update(status="FAILED", failed_at=_now(), error=f"{type(exc).__name__}: {exc}")
        _write_manifest(run_dir, manifest)
        raise
    return run_dir


def _finish(run_dir: Path, manifest: Dict[str, Any], data_dir: Path, cfg: DetectorRunConfig, yolo_factory) -> None:
    best = run_dir / "train" / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished without {best}")
    val = yolo_factory(str(best)).val(data=str(data_dir / "data.yaml"), split="val", imgsz=cfg.imgsz,
                                      batch=cfg.batch, project=str(run_dir), name="val_best", exist_ok=True)
    metrics = {"split": "val", "checkpoint": "best.pt", "selection": "Ultralytics fitness on val",
               **_metrics_dict(val)}
    (run_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=1))
    outputs = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name not in ("run_manifest.json",) and p.suffix in (".pt", ".json", ".csv", ".yaml"):
            outputs[p.relative_to(run_dir).as_posix()] = sha256_file(p)
    manifest.update(status="COMPLETED_VAL", finished_at=_now(), val_metrics=metrics, output_hashes=outputs)
    _write_manifest(run_dir, manifest)


def evaluate_test_once(run_dir: Path, *, reason: str, requested_by: str,
                       yolo_factory: Callable[[str], Any] = _ultralytics_factory) -> Dict[str, Any]:
    """Evaluate ``best.pt`` on the locked test partition exactly once per run."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    if manifest.get("status") != "COMPLETED_VAL":
        raise RuntimeError("Test evaluation requires a completed, validated run")
    if manifest.get("test_evaluated"):
        raise RuntimeError("Test partition already evaluated for this run; refusing repeat access")
    if not reason.strip() or not requested_by.strip():
        raise ValueError("reason and requested_by are required")
    cfg = DetectorRunConfig(**manifest["config"])
    lock = MembershipLock.load(Path(cfg.lock_path))
    lock.verify(require_approval=True)
    if lock.membership_hash != manifest["data"]["membership_hash"]:
        raise MembershipLockError("Lock changed since training; refusing test evaluation")
    best = run_dir / "train" / "weights" / "best.pt"
    if sha256_file(best) != manifest["output_hashes"]["train/weights/best.pt"]:
        raise RuntimeError("best.pt changed after validation; refusing test evaluation")
    entry = {"at": _now(), "requested_by": requested_by, "reason": reason, "checkpoint_sha256": sha256_file(best)}
    with open(run_dir / "test_access_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    test_dir = Path(cfg.work_dir) / f"{cfg.run_id}_test_data"
    materialise_yolo_dataset(lock, Path(cfg.archive_path), test_dir, include_test=True)
    res = yolo_factory(str(best)).val(data=str(test_dir / "data.yaml"), split="test", imgsz=cfg.imgsz,
                                      batch=cfg.batch, project=str(run_dir), name="test_best", exist_ok=False)
    metrics = {"split": "test", "checkpoint": "best.pt", **_metrics_dict(res)}
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=1))
    manifest.update(test_evaluated=True, test_metrics=metrics, test_evaluated_at=entry["at"])
    _write_manifest(run_dir, manifest)
    return metrics


def _write_manifest(run_dir: Path, manifest: Dict[str, Any]) -> None:
    tmp = run_dir / "run_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1, default=str))
    tmp.replace(run_dir / "run_manifest.json")
