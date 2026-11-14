import pandas as pd
import hashlib
import json
from pathlib import Path
from typing import Dict, Any

from mem.governance.leakage import find_split_overlaps


class ManifestLeakageGuard:
    """
    Prevents data leakage by ensuring protected groups stay in one split,
    operating directly on a parquet manifest DataFrame (used by the
    detection pipeline, which works in pandas rather than record dicts).

    This used to be a second class also named ``SplitLock`` -- a different
    implementation of the same "lock" concept as
    ``mem.governance.split_lock.SplitLock``, confirmed by the Stage 0/1
    audits as a real naming collision. Renamed in Stage 2 to make clear it
    is a narrower, DataFrame-oriented leakage check, not an alternative
    SplitLock record type; see docs/DECISIONS.md for the resolution.

    Leakage detection is delegated to
    ``mem.governance.leakage.find_split_overlaps`` -- the same
    connected-relationship-aware check used everywhere else in Stage 2 --
    rather than the previous per-column-only ``groupby().nunique()`` scan,
    which independently checked each protected column but did not reuse the
    canonical detection logic.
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
        records = self.df.rename(columns={split_column: "split"}).to_dict("records")
        overlaps = find_split_overlaps(records)

        if overlaps:
            print(f"❌ LEAKAGE DETECTED: {len(overlaps)} protected group(s) leaked: {overlaps}")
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
