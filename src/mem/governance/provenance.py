"""Provenance: run manifests, dataset fingerprints, split locks, artifact registry."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class RunManifest:
    """Complete record of a run."""
    run_id: str = ""
    command: str = ""
    start_time: str = ""
    end_time: str = ""
    config: Dict[str, Any] = field(default_factory=dict)
    manifest_hash: str = ""
    split_lock_hash: str = ""
    dataset_fingerprints: Dict[str, str] = field(default_factory=dict)
    git_commit: str = ""
    python_version: str = ""
    package_versions: Dict[str, str] = field(default_factory=dict)
    torch_version: str = ""
    cuda_version: str = ""
    gpu_name: str = ""
    gpu_vram: str = ""
    seed: int = 42
    metrics: Dict[str, Any] = field(default_factory=dict)
    predictions_path: str = ""
    checkpoint_hash: str = ""
    logs_path: str = ""
    warnings: List[str] = field(default_factory=list)
    degraded: bool = False
    validation_status: str = "PENDING"
    acceptance_status: str = "PENDING"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())


@dataclass
class DatasetFingerprint:
    """Fingerprint of a dataset."""
    dataset_name: str = ""
    dataset_version: str = ""
    file_count: int = 0
    total_bytes: int = 0
    sha256: str = ""
    file_hashes: Dict[str, str] = field(default_factory=dict)

    def compute(self, directory: Path) -> None:
        """Compute fingerprint from directory."""
        self.file_count = 0
        self.total_bytes = 0
        self.file_hashes = {}
        hasher = hashlib.sha256()

        for filepath in sorted(directory.rglob("*")):
            if filepath.is_file():
                self.file_count += 1
                self.total_bytes += filepath.stat().st_size
                file_hash = hashlib.sha256(filepath.read_bytes()).hexdigest()
                self.file_hashes[str(filepath.relative_to(directory))] = file_hash
                hasher.update(file_hash.encode())

        self.sha256 = hasher.hexdigest()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class SplitLock:
    """Immutable split assignment record."""
    manifest_hash: str = ""
    split_hash: str = ""
    dataset_fingerprints: Dict[str, str] = field(default_factory=dict)
    seed: int = 42
    group_identifiers: Dict[str, List[str]] = field(default_factory=dict)
    timestamp: str = ""
    lock_status: str = "UNLOCKED"
    change_request_reference: str = ""

    def lock(self) -> None:
        """Lock the split."""
        self.timestamp = datetime.utcnow().isoformat()
        self.lock_status = "LOCKED"
        self.split_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Compute split hash."""
        data = json.dumps({
            "manifest_hash": self.manifest_hash,
            "dataset_fingerprints": self.dataset_fingerprints,
            "seed": self.seed,
            "group_identifiers": self.group_identifiers,
            "timestamp": self.timestamp,
        }, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()

    def verify(self) -> bool:
        """Verify split lock integrity."""
        if self.lock_status != "LOCKED":
            return False
        return self.split_hash == self._compute_hash()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class ArtifactRegistry:
    """Registry of all artifacts with hashes."""
    artifacts: Dict[str, str] = field(default_factory=dict)

    def register(self, name: str, filepath: Path) -> str:
        """Register an artifact and return its hash."""
        sha256 = hashlib.sha256(filepath.read_bytes()).hexdigest()
        self.artifacts[name] = sha256
        return sha256

    def verify(self, name: str, filepath: Path) -> bool:
        """Verify an artifact's hash."""
        if name not in self.artifacts:
            return False
        expected = self.artifacts[name]
        actual = hashlib.sha256(filepath.read_bytes()).hexdigest()
        return expected == actual

    def to_dict(self) -> dict:
        return {"artifacts": self.artifacts}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class ChangeRequest:
    """Change request for model/data changes."""
    change_request_id: str = ""
    date: str = ""
    author: str = ""
    title: str = ""
    reason: str = ""
    description: str = ""
    impact_analysis: Dict[str, Any] = field(default_factory=dict)
    implementation: Dict[str, Any] = field(default_factory=dict)
    validation: Dict[str, Any] = field(default_factory=dict)
    approval: Dict[str, str] = field(default_factory=dict)
    status: str = "DRAFT"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def get_git_commit() -> str:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def get_package_versions() -> Dict[str, str]:
    """Get versions of key packages."""
    versions = {}
    packages = ["torch", "torchvision", "numpy", "pandas", "sklearn", "PIL", "yaml", "timm"]
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def get_gpu_info() -> tuple:
    """Get GPU name and VRAM."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB"
            return name, vram
    except Exception:
        pass
    return "CPU", "N/A"


def create_run_id() -> str:
    """Create unique run ID."""
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    random_suffix = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    return f"run_{timestamp}_{random_suffix}"
