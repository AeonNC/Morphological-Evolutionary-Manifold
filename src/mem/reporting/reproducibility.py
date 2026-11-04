import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import hashlib
import json

class RunManifest:
    """
    Immutable record of a specific research run.
    """
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.data = {
            "run_id": run_id,
            "git_commit": "unknown",
            "config_hash": None,
            "split_lock_hash": None,
            "checkpoint_hashes": {},
            "metrics": {},
            "status": "verified"
        }

    def update_config(self, config: Dict[str, Any]):
        self.data["config_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    def update_metrics(self, metrics: Dict[str, Any]):
        self.data["metrics"] = metrics

    def save(self, path: Path):
        with open(path, 'w') as f:
            json.dump(self.data, f, indent=4)

def freeze_artifacts(artifact_paths: List[Path], run_manifest: RunManifest):
    """
    Computes hashes for all final artifacts and adds them to the manifest.
    """
    for path in artifact_paths:
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha.update(chunk)
        run_manifest.data["checkpoint_hashes"][path.name] = sha.hexdigest()
