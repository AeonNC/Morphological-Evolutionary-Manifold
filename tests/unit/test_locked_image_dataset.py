"""LockedImageDataset / uint8 cache: membership, hash and label checks."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from PIL import Image

from mem.data.locked_image_dataset import CachedArrayDataset, LockedImageDataset, build_uint8_cache
from mem.detection.membership_lock import MembershipLock, MembershipLockError


def _setup(tmp_path):
    root = tmp_path / "data"
    members = {}
    for i, (cls, split) in enumerate([("a", "train"), ("a", "train"), ("b", "train"), ("a", "val"), ("b", "val")]):
        p = root / cls / f"{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((10, 12, 3), i * 40, np.uint8)).save(p)
        members[f"x:{cls}/{i}"] = {"split": split, "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                   "member": f"{cls}.zip::{cls}/{i}.png", "label": cls}
    lock = MembershipLock("x", "a", members, {}, [], {}).seal()
    lock.record_approval(approved_by="T", approved_membership_hash=lock.membership_hash, evidence="test")
    return lock, root


def test_only_partition_members_with_hash_check(tmp_path):
    lock, root = _setup(tmp_path)
    ds = LockedImageDataset(lock, "val", root, {"a": 0, "b": 1})
    assert len(ds) == 2 and sorted(ds.labels) == [0, 1]
    (root / "a" / "3.png").write_bytes(b"tampered")
    with pytest.raises(MembershipLockError, match="hash"):
        LockedImageDataset(lock, "val", root, {"a": 0, "b": 1})


def test_unknown_label_rejected(tmp_path):
    lock, root = _setup(tmp_path)
    with pytest.raises(MembershipLockError, match="label"):
        LockedImageDataset(lock, "train", root, {"a": 0})


def test_cache_matches_membership(tmp_path):
    torch = pytest.importorskip("torch")
    lock, root = _setup(tmp_path)
    ds = LockedImageDataset(lock, "train", root, {"a": 0, "b": 1})
    cp = build_uint8_cache(ds, tmp_path / "c.npy", 16)
    c = CachedArrayDataset(cp, lock.ids("train"))
    item = c[0]
    assert item["images"].shape == (3, 16, 16) and item["images"].dtype == torch.uint8
    with pytest.raises(MembershipLockError):
        CachedArrayDataset(cp, lock.ids("val"))
    with pytest.raises(FileExistsError):
        build_uint8_cache(ds, cp, 16)


def test_gpu_transform_shapes():
    torch = pytest.importorskip("torch")
    from mem.data.locked_image_dataset import gpu_batch_transform
    x = torch.randint(0, 255, (4, 3, 16, 16), dtype=torch.uint8)
    for train in (True, False):
        y = gpu_batch_transform(x, train=train)
        assert y.shape == (4, 3, 16, 16) and y.dtype == torch.float32 and torch.isfinite(y).all()


def test_kept_indices_excludes_labels_and_rejects_unknown(tmp_path):
    from mem.training.cell_classifier_run import kept_indices
    lock, _ = _setup(tmp_path)
    mapping = {"a": 0, "b": 1}
    ids = lock.ids("train")
    kept = kept_indices(lock, "train", mapping, ["b"])
    assert all(lock.members[ids[i]]["label"] == "a" for i in kept) and len(kept) == 2
    assert kept_indices(lock, "val", mapping, []) == [0, 1]
    with pytest.raises(ValueError, match="not in lock"):
        kept_indices(lock, "train", mapping, ["zzz"])


def test_cache_build_refuses_existing_partial(tmp_path):
    pytest.importorskip("torch")
    lock, root = _setup(tmp_path)
    ds = LockedImageDataset(lock, "train", root, {"a": 0, "b": 1})
    (tmp_path / "c.partial").write_bytes(b"other writer")
    with pytest.raises(FileExistsError, match="concurrent"):
        build_uint8_cache(ds, tmp_path / "c.npy", 16)
    assert (tmp_path / "c.partial").read_bytes() == b"other writer"  # untouched


def test_cache_build_creates_missing_parent_dir(tmp_path):
    pytest.importorskip("torch")
    lock, root = _setup(tmp_path)
    ds = LockedImageDataset(lock, "train", root, {"a": 0, "b": 1})
    out = tmp_path / "new" / "deeper" / "c.npy"
    build_uint8_cache(ds, out, 16)
    assert out.exists() and not out.with_suffix(".partial").exists()
