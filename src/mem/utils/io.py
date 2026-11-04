"""IO utilities: safe file operations."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_save_json(data: Any, path: Path, indent: int = 2) -> None:
    """Safely save JSON to file (atomic write)."""
    path = Path(path)
    ensure_dir(path.parent)
    # Write to temp file first
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=path.parent,
        suffix=".tmp",
        delete=False,
        encoding="utf-8",
    ) as f:
        json.dump(data, f, indent=indent, default=str)
        temp_path = f.name
    # Atomic rename
    os.replace(temp_path, path)


def safe_load_json(path: Path) -> Any:
    """Safely load JSON from file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_save_yaml(data: Any, path: Path) -> None:
    """Safely save YAML to file."""
    import yaml
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, default_flow_style=False)


def safe_load_yaml(path: Path) -> Any:
    """Safely load YAML from file."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_file_hash(path: Path, algorithm: str = "sha256") -> str:
    """Compute file hash."""
    import hashlib
    hasher = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def safe_copy(src: Path, dst: Path) -> None:
    """Safely copy file."""
    import shutil
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def safe_move(src: Path, dst: Path) -> None:
    """Safely move file."""
    import shutil
    ensure_dir(dst.parent)
    shutil.move(str(src), str(dst))
