"""Dataset fingerprinting for integrity verification."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class DatasetFingerprint:
    """Fingerprint of a dataset for integrity verification."""
    dataset_name: str = ""
    dataset_version: str = ""
    file_count: int = 0
    total_bytes: int = 0
    sha256: str = ""
    file_hashes: Dict[str, str] = field(default_factory=dict)
    created_at: str = ""

    def compute(self, directory: Path) -> None:
        """Compute fingerprint from directory."""
        from datetime import datetime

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
        self.created_at = datetime.utcnow().isoformat()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Path) -> None:
        """Save fingerprint to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())

    @classmethod
    def load(cls, path: Path) -> "DatasetFingerprint":
        """Load fingerprint from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def verify(self, directory: Path) -> bool:
        """Verify directory matches fingerprint."""
        current = DatasetFingerprint(dataset_name=self.dataset_name, dataset_version=self.dataset_version)
        current.compute(directory)
        return current.sha256 == self.sha256


def compute_dataset_fingerprint(
    dataset_name: str,
    dataset_version: str,
    directory: Path,
) -> DatasetFingerprint:
    """Compute fingerprint for a dataset directory."""
    fingerprint = DatasetFingerprint(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
    )
    fingerprint.compute(directory)
    return fingerprint
