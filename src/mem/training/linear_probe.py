"""Layer 05 frozen-feature baseline: linear probe on frozen pretrained embeddings.

A pretrained backbone is used as a fixed feature extractor (no gradient
updates). Per-cell embeddings for the locked train and val partitions are
saved with record ids, and a multinomial logistic regression is fitted on
**train only** (feature standardisation also fitted on train only), then
evaluated on val with the same report as the fine-tuned runs. Test is never
loaded.

This answers "how much does fine-tuning add over generic pretrained
features?", the comparison the ablation ladder needs before attributing
gains to ViT/GLA/SupCon.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from mem.detection.membership_lock import MembershipLock
from mem.training.cell_classifier_run import classification_report


@dataclass
class ProbeConfig:
    run_id: str
    lock_path: str
    cache_dir: str
    runs_root: str
    extractor: str = "resnet50_imagenet"  # recorded; see build_extractor
    image_size: int = 224
    batch_size: int = 128
    C: float = 1.0
    max_iter: int = 3000
    seed: int = 42


def build_extractor(name: str):
    """Return (module, out_dim, weights_tag). Only extractors with a known,
    recorded weight source are allowed; no silent fallback."""
    import torch
    if name == "resnet50_imagenet":
        import torchvision.models as tvm
        w = tvm.ResNet50_Weights.IMAGENET1K_V2
        m = tvm.resnet50(weights=w)
        m.fc = torch.nn.Identity()
        return m, 2048, f"torchvision {w}"
    raise ValueError(f"unknown extractor {name!r}")


def extract(model, dataset, *, batch_size: int, device, transform: Callable) -> Tuple[np.ndarray, List[str], np.ndarray]:
    import torch
    from torch.utils.data import DataLoader

    from mem.data.locked_image_dataset import collate
    model.eval().to(device)
    feats, ids, ys = [], [], []
    with torch.no_grad():
        for b in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate):
            x = transform(b["images"].to(device), train=False)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                f = model(x)
            feats.append(f.float().cpu().numpy())
            ids += b["record_id"]
            ys.append(b["labels"]["cell_type"].numpy())
    return np.concatenate(feats), ids, np.concatenate(ys)


def fit_and_evaluate(Xtr, ytr, Xva, yva, names: List[str], *, C: float, max_iter: int, seed: int) -> Dict[str, Any]:
    """Standardise on train only, fit multinomial logistic regression on train, report on val."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
    clf.fit(scaler.transform(Xtr), ytr)
    pred = clf.predict(scaler.transform(Xva))
    rep = classification_report(list(map(int, yva)), list(map(int, pred)), names)
    rep["n_iter"] = int(np.max(clf.n_iter_))
    rep["converged"] = bool(np.max(clf.n_iter_) < max_iter)
    return rep


def run_linear_probe(cfg: ProbeConfig, *, extractor_factory: Optional[Callable] = None) -> Path:
    import torch

    from mem.data.locked_image_dataset import CachedArrayDataset, gpu_batch_transform
    from mem.detection.train_run import environment_fingerprint

    run_dir = Path(cfg.runs_root) / cfg.run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    lock = MembershipLock.load(Path(cfg.lock_path))
    lock.verify(require_approval=True)
    names = sorted({m["label"] for m in lock.members.values()})
    run_dir.mkdir(parents=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dim, tag = (extractor_factory or build_extractor)(cfg.extractor)
    data = {}
    for sp in ("train", "val"):
        cp = Path(cfg.cache_dir) / f"{lock.membership_hash[:12]}_{sp}_{cfg.image_size}.npy"
        ds = CachedArrayDataset(cp, lock.ids(sp))
        X, ids, y = extract(model, ds, batch_size=cfg.batch_size, device=dev, transform=gpu_batch_transform)
        if ids != lock.ids(sp):
            raise RuntimeError("embedding row order differs from lock membership")
        np.save(run_dir / f"emb_{sp}.npy", X)
        (run_dir / f"emb_{sp}.index.json").write_text(json.dumps(
            {"split": sp, "ids": ids, "dim": int(X.shape[1]), "extractor": cfg.extractor, "weights": tag,
             "membership_hash": lock.membership_hash,
             "emb_sha256": hashlib.sha256((run_dir / f"emb_{sp}.npy").read_bytes()).hexdigest()}))
        data[sp] = (X, y)
    rep = fit_and_evaluate(*data["train"], *data["val"], names, C=cfg.C, max_iter=cfg.max_iter, seed=cfg.seed)
    rep.update(split="val", model=f"linear probe on frozen {cfg.extractor}", weights=tag)
    (run_dir / "val_metrics.json").write_text(json.dumps(rep, indent=1))
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run_id": cfg.run_id, "config": asdict(cfg), "membership_hash": lock.membership_hash,
        "environment": environment_fingerprint(), "finished_at": datetime.now(timezone.utc).isoformat(),
        "val_summary": {k: rep[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "n", "converged")},
        "test_evaluated": False}, indent=1, default=str))
    return run_dir
