"""Artifact inventory and integrity validation.

Records every artifact with its relative path, type, SHA-256, byte
size, timestamp, producing module, and required/optional flag.
Rejects paths outside the run root and detects changed, missing,
stale, or run-mismatched artifacts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ArtifactRecord:
    """Record of a single artifact."""
    relative_path: str
    artifact_type: str
    sha256: str
    byte_size: int
    timestamp: str
    producing_module: str
    required: bool = True
    run_id: str = ""
    config_hash: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class ArtifactInventory:
    """Inventory of all artifacts in a run.

    Args:
        run_dir: Run root directory.
        run_id: Run identifier (recorded for consistency checks).
        config_hash: Hash of the resolved config that produced artifacts.
    """

    def __init__(
        self,
        run_dir: Path,
        run_id: str = "",
        config_hash: str = "",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.config_hash = config_hash
        self.artifacts: List[ArtifactRecord] = []

    def add_artifact(
        self,
        relative_path: str,
        artifact_type: str,
        producing_module: str,
        required: bool = True,
        run_id: Optional[str] = None,
        config_hash: Optional[str] = None,
    ) -> ArtifactRecord:
        """Add an artifact to the inventory.

        Raises:
            FileNotFoundError: If the artifact does not exist.
            ValueError: If the resolved path escapes the run root.
        """
        full_path = self.run_dir / relative_path

        # Path traversal guard: resolved path must remain under run root.
        try:
            resolved = full_path.resolve()
            resolved.relative_to(self.run_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Artifact path escapes run root: {relative_path}"
            ) from exc

        if not full_path.exists():
            raise FileNotFoundError(f"Artifact not found: {full_path}")

        sha256 = compute_file_hash(full_path)
        byte_size = full_path.stat().st_size

        record = ArtifactRecord(
            relative_path=str(relative_path),
            artifact_type=artifact_type,
            sha256=sha256,
            byte_size=byte_size,
            timestamp=datetime.utcnow().isoformat(),
            producing_module=producing_module,
            required=required,
            run_id=run_id if run_id is not None else self.run_id,
            config_hash=config_hash if config_hash is not None else self.config_hash,
        )
        self.artifacts.append(record)
        return record

    def to_dict(self) -> dict:
        return {
            "run_dir": str(self.run_dir),
            "run_id": self.run_id,
            "config_hash": self.config_hash,
            "artifact_count": len(self.artifacts),
            "artifacts": [a.to_dict() for a in self.artifacts],
        }

    def save(self, path: Optional[Path] = None) -> Path:
        """Save inventory to file."""
        if path is None:
            path = self.run_dir / "artifact_inventory.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return path

    def verify_integrity(self) -> Dict[str, Any]:
        """Verify all artifacts exist, are in-root, and match hashes.

        Also detects run-ID/config mismatches (stale artifacts produced
        by a different run or configuration).
        """
        results: Dict[str, Any] = {
            "all_passed": True,
            "checked": 0,
            "passed": 0,
            "failed": 0,
            "errors": [],
        }

        run_root = self.run_dir.resolve()

        for artifact in self.artifacts:
            results["checked"] += 1
            full_path = self.run_dir / artifact.relative_path

            # Existence
            if not full_path.exists():
                results["all_passed"] = False
                results["failed"] += 1
                results["errors"].append(f"Missing: {artifact.relative_path}")
                continue

            # Path containment
            try:
                full_path.resolve().relative_to(run_root)
            except ValueError:
                results["all_passed"] = False
                results["failed"] += 1
                results["errors"].append(f"Path outside run dir: {artifact.relative_path}")
                continue

            # Hash
            current_hash = compute_file_hash(full_path)
            if current_hash != artifact.sha256:
                results["all_passed"] = False
                results["failed"] += 1
                results["errors"].append(f"Hash mismatch: {artifact.relative_path}")
                continue

            # Run-ID / config consistency (stale artifact detection)
            if self.run_id and artifact.run_id and artifact.run_id != self.run_id:
                results["all_passed"] = False
                results["failed"] += 1
                results["errors"].append(
                    f"Stale artifact (run_id {artifact.run_id} != {self.run_id}): "
                    f"{artifact.relative_path}"
                )
                continue
            if self.config_hash and artifact.config_hash and artifact.config_hash != self.config_hash:
                results["all_passed"] = False
                results["failed"] += 1
                results["errors"].append(
                    f"Stale artifact (config mismatch): {artifact.relative_path}"
                )
                continue

            results["passed"] += 1

        return results

    def required_paths(self) -> List[str]:
        """Return the relative paths of all required artifacts."""
        return [a.relative_path for a in self.artifacts if a.required]


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_artifact_paths(run_dir: Path, inventory_path: Path) -> Dict[str, Any]:
    """Verify all artifact paths are within the run directory."""
    results: Dict[str, Any] = {
        "all_passed": True,
        "checked": 0,
        "errors": [],
    }

    with open(inventory_path, encoding="utf-8") as f:
        inventory = json.load(f)

    run_dir_resolved = run_dir.resolve()

    for artifact in inventory.get("artifacts", []):
        results["checked"] += 1
        artifact_path = (run_dir / artifact["relative_path"]).resolve()

        try:
            artifact_path.relative_to(run_dir_resolved)
        except ValueError:
            results["all_passed"] = False
            results["errors"].append(f"Path outside run dir: {artifact['relative_path']}")

    return results


def verify_required_files(run_dir: Path, required_paths: List[str]) -> Dict[str, Any]:
    """Verify all required files exist under the run directory.

    Returns:
        Dictionary with all_passed, missing list, and present list.
    """
    run_dir = Path(run_dir)
    missing: List[str] = []
    present: List[str] = []
    for rel in required_paths:
        if (run_dir / rel).exists():
            present.append(rel)
        else:
            missing.append(rel)
    return {
        "all_passed": not missing,
        "missing": missing,
        "present": present,
    }
