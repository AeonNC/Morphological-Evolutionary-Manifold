"""Embedding record schema for provenance-safe storage."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from mem.governance.schema_versioning import check_schema_version

EMBEDDING_RECORD_SCHEMA_VERSION = 1


@dataclass
class EmbeddingRecord:
    """Complete provenance record for an embedding."""
    schema_version: int = EMBEDDING_RECORD_SCHEMA_VERSION
    embedding_id: str = ""
    record_id: str = ""
    dataset_name: str = ""
    dataset_version: str = ""
    source_image_id: str = ""
    parent_image_id: str = ""
    patient_id: Optional[str] = None
    subject_id: Optional[str] = None
    specimen_id: Optional[str] = None
    slide_id: Optional[str] = None
    field_id: Optional[str] = None
    cell_id: Optional[str] = None
    split: str = ""
    split_lock_id: str = ""
    patch_source: str = ""
    patch_path: str = ""
    patch_file_sha256: str = ""
    patch_pixel_sha256: str = ""
    preprocessing_branch: str = ""
    preprocessing_config_hash: str = ""
    quality_status: str = ""
    model_run_id: str = ""
    model_checkpoint_hash: str = ""
    model_config_hash: str = ""
    backbone_name: str = ""
    embedding_dimension: int = 0
    embedding_vector: Optional[List[float]] = None
    contrastive_embedding_vector: Optional[List[float]] = None
    available_task_logits: Optional[Dict[str, List[float]]] = None
    available_task_probabilities: Optional[Dict[str, List[float]]] = None
    uncertainty_value: Optional[float] = None
    ood_status: str = ""
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbeddingRecord":
        """Deserialize, rejecting a missing/unknown ``schema_version``.

        Raises:
            UnknownSchemaVersionError: if ``schema_version`` is absent or
                not one this code knows how to read.
        """
        check_schema_version(
            data,
            schema_name="EmbeddingRecord",
            supported_versions=(EMBEDDING_RECORD_SCHEMA_VERSION,),
        )
        known_fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known_fields})

    def validate(self) -> None:
        """Validate embedding record."""
        if not self.embedding_id:
            raise ValueError("embedding_id is required")
        if not self.record_id:
            raise ValueError("record_id is required")
        if self.embedding_dimension <= 0:
            raise ValueError(f"embedding_dimension must be > 0, got {self.embedding_dimension}")
        if self.embedding_vector is not None:
            if len(self.embedding_vector) != self.embedding_dimension:
                raise ValueError(
                    f"embedding_vector length {len(self.embedding_vector)} != "
                    f"embedding_dimension {self.embedding_dimension}"
                )
