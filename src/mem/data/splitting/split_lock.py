import pandas as pd
import hashlib
import json
from pathlib import Path
from typing import Dict, Any

class SplitLock:
    """
    Prevents data leakage by ensuring protected groups stay in one split.
    Protected hierarchy: patient_id -> subject_id -> specimen_id -> slide_id -> parent_image_id.
    """
    def __init__(self, manifest_path: Path):
        self.df = pd.read_parquet(manifest_path)
        self.lock_file = manifest_path.parent / "split_lock.json"
        self.current_lock = self._load_lock()

    def _load_lock(self) -> Dict[str, Any]:
        if self.lock_file.exists():
            with open(self.lock_file, 'r') as f:
                return json.load(f)
        return {}

    def verify_no_leakage(self, split_column: str) -> bool:
        """
        Checks if any protected group is spread across different splits.
        """
        protected_cols = ['patient_id', 'subject_id', 'specimen_id', 'slide_id', 'parent_image_id']

        for col in protected_cols:
            if col not in self.df.columns:
                continue

            # Group by protected ID and check if there is more than one unique split value
            leakage = self.df.groupby(col)[split_column].nunique()
            leaked_groups = leakage[leakage > 1].index.tolist()

            if leaked_groups:
                print(f"❌ LEAKAGE DETECTED in {col}: {len(leaked_groups)} groups leaked.")
                return False

        return True

    def lock_split(self, split_column: str, seed: int):
        """
        Creates an immutable lock of the current split configuration.
        """
        if not self.verify_no_leakage(split_column):
            raise RuntimeError("Cannot lock split: Leakage detected.")

        manifest_hash = self._get_df_hash()
        lock_data = {
            "manifest_hash": manifest_hash,
            "split_column": split_column,
            "seed": seed,
            "status": "locked"
        }

        with open(self.lock_file, 'w') as f:
            json.dump(lock_data, f, indent=4)

        self.current_lock = lock_data
        return lock_data

    def _get_df_hash(self) -> str:
        """Computes a hash of the dataframe to ensure the data hasn't changed."""
        return hashlib.sha256(pd.util.hash_pandas_object(self.df).values).hexdigest()
