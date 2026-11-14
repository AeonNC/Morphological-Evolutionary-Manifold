"""RunManifest model for persistent run artifacts.

The manifest is written at run start (status="running") and finalized
safely at completion. After an accepted run it is immutable: a SHA-256
manifest hash is frozen at finalization, and any later alteration is
detectable via ``verify_integrity``.
"""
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

from mem.governance.schema_versioning import check_schema_version

# Schema versions this code can read/write. Bump SCHEMA_VERSION (and add
# the new value to SUPPORTED_SCHEMA_VERSIONS, plus a migration if the
# shape changed incompatibly) whenever a field is removed, renamed, or
# repurposed. Purely additive fields with safe defaults do not require
# a bump.
SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)

VALID_STATUSES = ("pending", "running", "completed", "failed", "blocked")
VALID_ACCEPTANCE = (
    "PENDING",
    "PASS",
    "PASS_WITH_DOCUMENTED_LIMITATIONS",
    "BLOCKED",
    "FAILED",
)


@dataclass
class RunManifest:
    """Complete record of a run with all required fields."""
    # Schema
    schema_version: int = SCHEMA_VERSION

    # Identity
    run_id: str = ""
    stage: str = ""
    mode: str = ""
    status: str = "pending"  # pending, running, completed, failed, blocked
    command: str = ""
    manifest_hash: str = ""  # frozen at finalization; detects tampering

    # Timestamps
    created_at: str = ""
    started_at: str = ""
    completed_at: str = ""

    # Environment
    seed: int = 42
    device: str = "cpu"
    cuda_available: bool = False
    gpu_name: Optional[str] = None
    gpu_vram_gb: Optional[float] = None
    amp_requested: bool = False
    amp_enabled: bool = False
    amp_reason: str = ""
    python_version: str = ""
    torch_version: str = ""
    torchvision_version: str = ""
    numpy_version: str = ""
    platform: str = ""
    git_commit_hash: str = ""
    git_dirty_state: bool = False

    # Config
    resolved_config_path: str = ""
    resolved_config_hash: str = ""

    # Data
    dataset_type: str = ""
    dataset_fingerprint_hash: str = ""
    dataset_summary: Dict[str, Any] = field(default_factory=dict)

    # Split
    split_lock_path: str = ""
    split_lock_hash: str = ""

    # Model
    model_name: str = ""
    backbone_name: str = ""
    model_metadata: Dict[str, Any] = field(default_factory=dict)
    gla_enabled: bool = False
    supcon_enabled: bool = False
    task_configuration: Dict[str, Any] = field(default_factory=dict)

    # Training
    sampler_configuration: Dict[str, Any] = field(default_factory=dict)
    optimizer_configuration: Dict[str, Any] = field(default_factory=dict)
    scheduler_configuration: Dict[str, Any] = field(default_factory=dict)

    # Artifacts
    checkpoint_paths: Dict[str, str] = field(default_factory=dict)
    checkpoint_hashes: Dict[str, str] = field(default_factory=dict)
    embedding_paths: Dict[str, str] = field(default_factory=dict)
    calibration_path: str = ""

    # Status
    warnings: List[str] = field(default_factory=list)
    degraded_modes: List[str] = field(default_factory=list)
    research_only: bool = True
    clinical_claim_boundary: str = "No clinical claims made"
    acceptance_status: str = "PENDING"
    failure_reason: Optional[str] = None

    # ─── Serialization ───────────────────────────────────────────

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Path) -> None:
        """Save manifest to file (atomic)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "RunManifest":
        """Load manifest from file.

        Raises UnknownSchemaVersionError (a ValueError subclass) if the
        on-disk record has no schema_version, a non-integer one, or one
        this code does not know how to read. There is no silent
        fallback to "assume version 1".
        """
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        check_schema_version(
            data,
            schema_name="RunManifest",
            supported_versions=SUPPORTED_SCHEMA_VERSIONS,
        )
        return cls(**data)

    # ─── Validation ──────────────────────────────────────────────

    def validate(self) -> List[str]:
        """Validate required fields and value domains.

        Returns:
            List of error strings. Empty list means valid.
        """
        errors: List[str] = []
        if not self.run_id:
            errors.append("run_id is required")
        if not self.stage:
            errors.append("stage is required")
        if not self.status:
            errors.append("status is required")
        elif self.status not in VALID_STATUSES:
            errors.append(f"status must be one of {VALID_STATUSES}, got {self.status!r}")
        if not self.device:
            errors.append("device is required")
        if not self.acceptance_status:
            errors.append("acceptance_status is required")
        elif self.acceptance_status not in VALID_ACCEPTANCE:
            errors.append(
                f"acceptance_status must be one of {VALID_ACCEPTANCE}, "
                f"got {self.acceptance_status!r}"
            )
        if self.research_only is not True:
            errors.append("research_only must be True for synthetic runs")
        if not self.clinical_claim_boundary:
            errors.append("clinical_claim_boundary is required")
        return errors

    # ─── Immutability / tamper detection ─────────────────────────

    def compute_manifest_hash(self) -> str:
        """Compute SHA-256 over all manifest fields except manifest_hash."""
        data = self.to_dict()
        data.pop("manifest_hash", None)
        content = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()

    def finalize(self) -> None:
        """Freeze the manifest after accepted completion.

        Computes and stores the manifest hash so later tampering is
        detectable via ``verify_integrity``.
        """
        self.manifest_hash = self.compute_manifest_hash()

    def verify_integrity(self) -> bool:
        """Verify the manifest has not been altered since finalization.

        Returns:
            True if the stored manifest_hash matches the recomputed hash.
            False if the manifest was never finalized or has been altered.
        """
        if not self.manifest_hash:
            return False
        return self.compute_manifest_hash() == self.manifest_hash

    # ─── Legacy hash (backward compatible) ───────────────────────

    def compute_hash(self) -> str:
        """Compute a short hash of manifest content (excluding mutable fields)."""
        data = self.to_dict()
        data.pop("status", None)
        data.pop("completed_at", None)
        data.pop("acceptance_status", None)
        data.pop("failure_reason", None)
        data.pop("manifest_hash", None)
        content = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


def create_run_id() -> str:
    """Create a unique run ID."""
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    random_suffix = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    return f"run_{timestamp}_{random_suffix}"


def get_environment_info() -> Dict[str, str]:
    """Get environment information.

    ``torch`` is an optional heavy dependency: it is imported lazily here so
    that importing this module (and anything that depends on it, such as the
    CLI) does not require torch to be installed. When torch is absent the
    torch-derived fields are set to ``"not_installed"`` rather than raising.
    """
    info: Dict[str, str] = {
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = str(torch.cuda.get_device_properties(0).total_memory / 1e9)
    except ImportError:
        info["torch_version"] = "not_installed"
        info["cuda_available"] = "false"

    try:
        import torchvision
        info["torchvision_version"] = torchvision.__version__
    except ImportError:
        info["torchvision_version"] = "not_installed"

    try:
        import numpy
        info["numpy_version"] = numpy.__version__
    except ImportError:
        info["numpy_version"] = "not_installed"

    # Git info
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            info["git_commit_hash"] = result.stdout.strip()
    except Exception:
        info["git_commit_hash"] = "unknown"

    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            info["git_dirty_state"] = bool(result.stdout.strip())
    except Exception:
        info["git_dirty_state"] = False

    return info
