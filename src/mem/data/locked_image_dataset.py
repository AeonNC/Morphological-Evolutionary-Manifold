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
