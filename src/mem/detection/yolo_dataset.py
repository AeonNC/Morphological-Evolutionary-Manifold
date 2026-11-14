"""Materialise a YOLO dataset directory strictly from a membership lock.

The detector's native loader is pointed at the directory produced here,
never at the raw archive, so it cannot see excluded or unlocked images.
Each image's bytes are re-hashed and must equal the locked ``file_sha256``.
Labels are copied from the archive's ``labels/<official split>/`` folder.

The test partition is written only when ``include_test=True`` (an explicit,
logged decision); otherwise ``data.yaml`` has no ``test`` entry.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Dict, Optional

from mem.detection.membership_lock import MembershipLock, MembershipLockError

TXL_PBC_NAMES = ["WBC", "RBC", "Platelet"]


def _label_member(image_member: str) -> str:
    parts = image_member.split("/")
    i = len(parts) - 3  # .../images/<split>/<file>
    if parts[i] != "images":
        raise MembershipLockError(f"Unexpected image path layout: {image_member}")
    parts[i] = "labels"
    parts[-1] = parts[-1].rsplit(".", 1)[0] + ".txt"
    return "/".join(parts)


def materialise_yolo_dataset(
    lock: MembershipLock,
    archive: Path,
    out_dir: Path,
    *,
    include_test: bool = False,
    names=TXL_PBC_NAMES,
    require_approval: bool = True,
) -> Dict[str, object]:
    """Write ``out_dir/{images,labels}/{train,val[,test]}`` and ``data.yaml``.

    Raises ``MembershipLockError`` on an unapproved/tampered lock, a hash
    mismatch, or a missing label. Refuses a non-empty ``out_dir``.
    """
    lock.verify(require_approval=require_approval)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to write into non-empty {out_dir}")
    splits = ["train", "val"] + (["test"] if include_test else [])
    written = {s: 0 for s in splits}
    with zipfile.ZipFile(archive) as z:
        for split in splits:
            (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            for rid in lock.ids(split):
                m = lock.members[rid]
                data = z.read(m["member"])
                if hashlib.sha256(data).hexdigest() != m["file_sha256"]:
                    raise MembershipLockError(f"Hash mismatch for {rid}: archive content differs from lock")
                try:
                    label = z.read(_label_member(m["member"]))
                except KeyError:
                    raise MembershipLockError(f"Missing label for {rid}") from None
                stem = rid.split(":", 1)[1]
                ext = m["member"].rsplit(".", 1)[1]
                (out_dir / "images" / split / f"{stem}.{ext}").write_bytes(data)
                (out_dir / "labels" / split / f"{stem}.txt").write_bytes(label)
                written[split] += 1
    yaml_lines = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", "val: images/val"]
    if include_test:
        yaml_lines.append("test: images/test")
    yaml_lines.append(f"names: {json.dumps(dict(enumerate(names)))}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    record = {
        "membership_hash": lock.membership_hash,
        "archive": str(archive),
        "written": written,
        "include_test": include_test,
        "excluded_not_written": len(lock.excluded),
    }
    (out_dir / "materialisation.json").write_text(json.dumps(record, indent=1))
    return record
