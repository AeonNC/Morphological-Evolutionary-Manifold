"""Torch dataset that serves only members of one locked partition.

Membership, labels and file hashes come from a sealed, approved
``MembershipLock``; the caller chooses the partition but cannot add records.
Images are read from an extracted copy (``root`` + the member path inside
its archive) and every file is hash-checked once at construction.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional

from mem.detection.membership_lock import MembershipLock, MembershipLockError


class LockedImageDataset:
    def __init__(
        self,
        lock: MembershipLock,
        split: str,
        root: Path,
        label_to_index: Dict[str, int],
        task: str = "cell_type",
        transform: Optional[Callable] = None,
        verify_hashes: bool = True,
    ) -> None:
        lock.verify(require_approval=True)
        self.split = split
        self.ids: List[str] = lock.ids(split)
        if not self.ids:
            raise MembershipLockError(f"partition {split!r} is empty")
        self.task = task
        self.transform = transform
        self.root = Path(root)
        self.label_to_index = dict(label_to_index)
        self.paths, self.labels = [], []
        for rid in self.ids:
            m = lock.members[rid]
            lab = m.get("label")
            if lab not in self.label_to_index:
                raise MembershipLockError(f"{rid}: label {lab!r} not in the label mapping")
            p = self.root / m["member"].split("::", 1)[-1]
            if verify_hashes:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                if h != m["file_sha256"]:
                    raise MembershipLockError(f"{rid}: file hash differs from lock")
            self.paths.append(p)
            self.labels.append(self.label_to_index[lab])

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        import torch
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        x = self.transform(img) if self.transform else img
        y = torch.tensor(self.labels[i], dtype=torch.long)
        return {"images": x, "labels": {self.task: y}, "label_masks": {self.task: torch.tensor(True)},
                "record_id": self.ids[i]}


def collate(batch):
    import torch
    out = {"images": torch.stack([b["images"] for b in batch]), "record_id": [b["record_id"] for b in batch]}
    tasks = batch[0]["labels"].keys()
    out["labels"] = {t: torch.stack([b["labels"][t] for b in batch]) for t in tasks}
    out["label_masks"] = {t: torch.stack([b["label_masks"][t] for b in batch]) for t in tasks}
    return out


# ─── Decoded-image cache (for CPU-starved runtimes) ──────────────────────────

def build_uint8_cache(ds: "LockedImageDataset", out_path: Path, size: int) -> Path:
    """Decode every image of ``ds`` once, resize to ``size``x``size`` and store as a
    uint8 memmap ``[N, size, size, 3]`` plus an index JSON (record ids, labels,
    membership hash of the source lock). Refuses to overwrite."""
    import json as _json

    import numpy as np
    from PIL import Image

    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(out_path)
    tmp = out_path.with_suffix(".partial")
    if tmp.exists():
        # Another process is building this cache (or a build died). Opening it with w+ would
        # truncate the other writer's memory map (SIGBUS / zeroed images). Refuse instead.
        raise FileExistsError(f"{tmp} exists: concurrent or interrupted cache build; inspect and remove it first")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(ds), size, size, 3))
    for i, p in enumerate(ds.paths):
        with Image.open(p) as im:
            arr[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    arr.flush()
    del arr
    tmp.rename(out_path)
    out_path.with_suffix(".index.json").write_text(_json.dumps(
        {"split": ds.split, "ids": ds.ids, "labels": ds.labels, "size": size,
         "resize": "PIL bilinear to square", "label_to_index": ds.label_to_index}))
    return out_path


class CachedArrayDataset:
    """Serves a uint8 cache built by :func:`build_uint8_cache` for one partition.

    The index must match the lock's current membership for that partition
    (checked against ``expected_ids``). Returns uint8 CHW tensors; normalisation
    and augmentation happen on the GPU (see :func:`gpu_batch_transform`).
    """

    def __init__(self, path: Path, expected_ids: List[str], task: str = "cell_type") -> None:
        import json as _json

        import numpy as np

        path = Path(path)
        idx = _json.loads(path.with_suffix(".index.json").read_text())
        if idx["ids"] != list(expected_ids):
            raise MembershipLockError(f"cache {path.name} does not match the lock's {idx['split']} membership")
        self.arr = np.load(path, mmap_mode="r")
        self.ids, self.labels, self.task = idx["ids"], idx["labels"], task

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        import numpy as np
        import torch
        x = torch.from_numpy(np.array(self.arr[i])).permute(2, 0, 1)  # copy: memmap is read-only
        y = torch.tensor(self.labels[i], dtype=torch.long)
        return {"images": x, "labels": {self.task: y}, "label_masks": {self.task: torch.tensor(True)},
                "record_id": self.ids[i]}


# Ruifrok & Johnston stain vectors, as used by skimage.color.rgb2hed (rows: H, E, DAB).
RGB_FROM_HED = ((0.65, 0.70, 0.29), (0.07, 0.99, 0.11), (0.27, 0.57, 0.78))
#: Supported colour-augmentation modes for :func:`gpu_batch_transform`.
STAIN_AUG_MODES = ("none", "hed_light")


def hed_jitter(x, alpha, beta):
    """HED colour augmentation (Tellez et al. 2019, "HED-light" when alpha~U(0.95,1.05), beta~U(-0.05,0.05)).

    ``x``: float RGB in [0, 1], shape [B,3,H,W]. ``alpha``/``beta``: [B,3] per-image, per-channel
    scale and shift applied in the HED optical-density space, then mapped back to RGB.
    The H&E/DAB vectors are a generic colour basis here: MLL23 smears are May-Gruenwald-Giemsa
    stained, so this is a colour-space perturbation, not a stain-specific model.
    """
    import torch
    with torch.autocast(device_type=x.device.type, enabled=False):   # log/exp/matmul in float32
        x = x.float()
        m = torch.tensor(RGB_FROM_HED, dtype=torch.float32, device=x.device)
        m_inv = torch.linalg.inv(m)
        od = -torch.log(x.clamp_min(1e-6)).permute(0, 2, 3, 1)      # [B,H,W,3]
        hed = od @ m_inv                                              # no clamp: identity params must round-trip
        hed = hed * alpha.float()[:, None, None, :] + beta.float()[:, None, None, :]
        rgb = torch.exp(-(hed @ m)).permute(0, 3, 1, 2)
        return rgb.clamp(0, 1)


def gpu_batch_transform(x_uint8, *, train: bool, generator=None, stain_aug: str = "none"):
    """uint8 [B,3,H,W] on device -> normalised float. Train: random h/v flips,
    random 90-degree rotations and mild brightness scaling (label-preserving).
    ``stain_aug="hed_light"`` additionally applies :func:`hed_jitter` (train only);
    the default ``"none"`` is bit-identical to the transform used before this option existed."""
    import torch
    if stain_aug not in STAIN_AUG_MODES:
        raise ValueError(f"stain_aug must be one of {STAIN_AUG_MODES}, got {stain_aug!r}")
    x = x_uint8.float() / 255.0
    if train:
        b = x.shape[0]
        dev = x.device
        r = torch.rand(b, 4, device=dev, generator=generator)
        x = torch.where((r[:, 0] < 0.5)[:, None, None, None], x.flip(3), x)
        x = torch.where((r[:, 1] < 0.5)[:, None, None, None], x.flip(2), x)
        rot = r[:, 2] < 0.5
        if rot.any():
            x[rot] = torch.rot90(x[rot], 1, dims=(2, 3))
        bright = (1 + (r[:, 3] - 0.5) * 0.2)[:, None, None, None]
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * bright + mean * bright).clamp(0, 1)
        if stain_aug == "hed_light":
            u = torch.rand(b, 6, device=dev, generator=generator)
            x = hed_jitter(x, 0.95 + 0.1 * u[:, :3], -0.05 + 0.1 * u[:, 3:])
    m = torch.tensor([0.485, 0.456, 0.406], device=x.device)[None, :, None, None]
    s = torch.tensor([0.229, 0.224, 0.225], device=x.device)[None, :, None, None]
    return (x - m) / s
