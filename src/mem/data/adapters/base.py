import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import hashlib

class BaseDatasetAdapter:
    """Base class for all dataset adapters."""
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir

    def load_raw_data(self) -> pd.DataFrame:
        raise NotImplementedError

    def map_to_manifest(self, df: pd.DataFrame) -> pd.DataFrame:
        """Maps adapter-specific columns to MEM master manifest columns."""
        raise NotImplementedError

def build_master_manifest(adapters: List[BaseDatasetAdapter], output_path: Path):
    """
    Aggregates data from multiple adapters into the master manifest.
    """
    all_dfs = []
    for adapter in adapters:
        raw_df = adapter.load_raw_data()
        manifest_df = adapter.map_to_manifest(raw_df)
        all_dfs.append(manifest_df)

    master_df = pd.concat(all_dfs, ignore_index=True)

    # Add image hash for integrity
    master_df['image_sha256'] = master_df['image_path'].apply(
        lambda x: _compute_hash(x) if x and Path(x).exists() else None
    )

    master_df.to_parquet(output_path)
    return master_df

def _compute_hash(path: Path) -> str:
    sha256_hash = hashlib.sha256()
    with open(path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()
