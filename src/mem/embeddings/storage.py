"""Embedding storage in Parquet/NPZ format."""
from __future__ import annotations

import hashlib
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

        # Save metadata as JSONL. Row order here must match
        # embedding_vectors/contrastive_vectors/record_ids row order in the
        # NPZ exactly — both are built from the same single `for record in
        # records` pass above, so they are positionally aligned by
        # construction. A manifest records a hash of both files plus the
        # record_id sequence so a later `verify_integrity` call can detect
        # either file being edited, truncated, or reordered independently
        # of the other (tampering, not just corruption).
        metadata_path = run_dir / "metadata.jsonl"
        with open(metadata_path, "w") as f:
            for meta in metadata_records:
                f.write(json.dumps(meta, default=str) + "\n")

        manifest = {
            "run_id": run_id,
            "record_count": len(records),
            "record_ids": [r.record_id for r in records],
            "npz_sha256": _file_sha256(npz_path),
            "metadata_sha256": _file_sha256(metadata_path),
        }
        manifest_path = run_dir / "storage_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return {
            "npz": npz_path,
            "metadata": metadata_path,
            "manifest": manifest_path,
        }

    def load_embeddings(self, run_id: str, verify_integrity: bool = True) -> Dict[str, np.ndarray]:
        """Load embeddings from disk.

        Args:
            run_id: Run identifier.
            verify_integrity: If True (default), re-hash the NPZ and
                metadata files and compare against ``storage_manifest.json``
                before returning anything, failing closed on any mismatch
                (file edited/truncated after save, or the two files
                desynchronized) rather than silently returning data whose
                row alignment can no longer be trusted.

        Returns:
            Dictionary with loaded arrays.

        Raises:
            FileNotFoundError: If the embedding file (or, when
                ``verify_integrity``, the manifest) is missing.
            ValueError: If integrity verification fails.
        """
        run_dir = self.output_dir / run_id
        npz_path = run_dir / "embeddings.npz"

        if not npz_path.exists():
            raise FileNotFoundError(f"Embedding file not found: {npz_path}")

        if verify_integrity:
            manifest_path = run_dir / "storage_manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Storage manifest not found: {manifest_path}. "
                    "Refusing to load embeddings whose integrity cannot be verified "
                    "(pass verify_integrity=False to override)."
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metadata_path = run_dir / "metadata.jsonl"
            actual_npz_sha256 = _file_sha256(npz_path)
            actual_metadata_sha256 = _file_sha256(metadata_path) if metadata_path.exists() else None
            if actual_npz_sha256 != manifest.get("npz_sha256"):
                raise ValueError(
                    f"Integrity check failed for {npz_path}: file does not match "
                    "storage_manifest.json. It may have been modified after saving."
                )
            if actual_metadata_sha256 != manifest.get("metadata_sha256"):
                raise ValueError(
                    f"Integrity check failed for {metadata_path}: file does not match "
                    "storage_manifest.json. It may have been modified after saving."
                )

        data = np.load(npz_path, allow_pickle=False)
        return {key: data[key] for key in data.files}


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 of a file in chunks."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()
