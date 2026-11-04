"""Embedding storage in Parquet/NPZ format."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from mem.embeddings.schema import EmbeddingRecord


class EmbeddingStorage:
    """Storage for embedding records.

    Saves embeddings as NPZ + metadata Parquet.
    """

    def __init__(self, output_dir: Path) -> None:
        """Initialize storage.

        Args:
            output_dir: Output directory.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_embeddings(
        self,
        records: List[EmbeddingRecord],
        run_id: str,
    ) -> Dict[str, Path]:
        """Save embeddings to disk.

        Args:
            records: List of embedding records.
            run_id: Run identifier.

        Returns:
            Dictionary with paths to saved files.
        """
        if not records:
            raise ValueError("No embedding records to save")

        # Validate records
        for record in records:
            record.validate()

        # Check for NaN/Inf
        for record in records:
            if record.embedding_vector is not None:
                arr = np.array(record.embedding_vector)
                if np.isnan(arr).any() or np.isinf(arr).any():
                    raise ValueError(f"Embedding {record.embedding_id} contains NaN/Inf")

        # Save vectors as NPZ
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # Collect vectors
        vectors = []
        contrastive_vectors = []
        metadata_records = []

        for record in records:
            vectors.append(record.embedding_vector)
            contrastive_vectors.append(record.contrastive_embedding_vector)

            # Metadata (without large vectors)
            meta = record.to_dict()
            meta.pop("embedding_vector", None)
            meta.pop("contrastive_embedding_vector", None)
            metadata_records.append(meta)

        # Save NPZ
        npz_path = run_dir / "embeddings.npz"
        np.savez_compressed(
            npz_path,
            embedding_vectors=np.array(vectors),
            contrastive_vectors=np.array(contrastive_vectors) if contrastive_vectors[0] is not None else np.array([]),
            record_ids=np.array([r.record_id for r in records]),
        )

        # Save metadata as JSONL
        metadata_path = run_dir / "metadata.jsonl"
        with open(metadata_path, "w") as f:
            for meta in metadata_records:
                f.write(json.dumps(meta, default=str) + "\n")

        return {
            "npz": npz_path,
            "metadata": metadata_path,
        }

    def load_embeddings(self, run_id: str) -> Dict[str, np.ndarray]:
        """Load embeddings from disk.

        Args:
            run_id: Run identifier.

        Returns:
            Dictionary with loaded arrays.
        """
        run_dir = self.output_dir / run_id
        npz_path = run_dir / "embeddings.npz"

        if not npz_path.exists():
            raise FileNotFoundError(f"Embedding file not found: {npz_path}")

        data = np.load(npz_path, allow_pickle=False)
        return {key: data[key] for key in data.files}
