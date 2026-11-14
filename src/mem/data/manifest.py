"""Manifest builder: creates master manifest from raw data.

Each record represents a full-field image, a direct cell image, or an extracted patch.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from mem.governance.schema_versioning import check_schema_version, UnknownSchemaVersionError

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    pd = None

# Schema version for ManifestRecord's on-disk shape (see Stage 2 KNOWN_ISSUES
# #11: this record previously had no schema_version at all). Bump this (and
# add a migration) if a field is removed, renamed, or repurposed.
MANIFEST_SCHEMA_VERSION = 1
SUPPORTED_MANIFEST_SCHEMA_VERSIONS = (1,)


class ManifestRecord(BaseModel):
    """A single record in the master manifest."""

    schema_version: int = MANIFEST_SCHEMA_VERSION

    # Required fields
    record_id: str = Field(..., description="Unique record identifier")
    dataset_name: str = Field(..., description="Dataset name")
    dataset_version: str = Field(..., description="Dataset version")
    image_path: str = Field(..., description="Path to image file")

    # Provenance fields
    source_url: str = ""
    download_date: str = ""
    license: str = ""
    citation_required: bool = False
    original_file_id: str = ""

    # Image properties
    image_sha256: str = ""
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    image_format: str = ""
    magnification: Optional[str] = None
    stain_type: Optional[str] = None
    scanner_or_camera: Optional[str] = None
    source_domain: str = ""

    # Group identifiers (for split protection)
    patient_id: Optional[str] = None
    subject_id: Optional[str] = None
    specimen_id: Optional[str] = None
    slide_id: Optional[str] = None
    field_id: Optional[str] = None
    cell_id: Optional[str] = None
    parent_image_id: Optional[str] = None

    # Split assignment
    split: str = ""
    split_group_id: str = ""

    # Labels
    cell_type_label: Optional[str] = None
    morphology_labels_json: Optional[str] = None
    disease_label: Optional[str] = None
    leukemia_category: Optional[str] = None
    blast_label: Optional[str] = None
    genetic_entity_label: Optional[str] = None
    mutation_label: Optional[str] = None
    fusion_label: Optional[str] = None
    mrd_reference_label: Optional[str] = None
    treatment_timepoint: Optional[str] = None

    # Image type flags
    is_full_field: bool = False
    is_cropped_cell: bool = False
    is_synthetic: bool = False
    synthetic_recipe_id: Optional[str] = None
    detector_source: Optional[str] = None
    bounding_box_xyxy: Optional[str] = None
    patch_padding: Optional[int] = None

    # Quality metrics
    quality_blur_score: Optional[float] = None
    quality_brightness_score: Optional[float] = None
    quality_saturation_score: Optional[float] = None

    # Duplicate detection
    duplicate_cluster_id: Optional[str] = None
    near_duplicate_cluster_id: Optional[str] = None

    # Quality flags
    data_quality_flag: str = "OK"
    annotation_confidence: Optional[str] = None
    notes: Optional[str] = None

    def to_dict(self) -> dict:
        return self.model_dump()


class ManifestBuilder:
    """Builds master manifest from raw data."""

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = Path(output_dir) if output_dir else Path("data/manifests")
        self.records: List[ManifestRecord] = []

    def add_record(self, record: ManifestRecord) -> None:
        """Add a record to the manifest."""
        self.records.append(record)

    def add_image_records(
        self,
        image_paths: List[Path],
        dataset_name: str,
        dataset_version: str,
        **kwargs,
    ) -> None:
        """Add multiple image records to the manifest."""
        for img_path in image_paths:
            if not img_path.exists():
                continue

            # Compute hash
            sha256 = hashlib.sha256(img_path.read_bytes()).hexdigest()

            # Get image dimensions
            width, height = None, None
            try:
                from PIL import Image
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception:
                pass

            record = ManifestRecord(
                record_id=f"{dataset_name}_{img_path.stem}",
                dataset_name=dataset_name,
                dataset_version=dataset_version,
                image_path=str(img_path),
                image_sha256=sha256,
                image_width=width,
                image_height=height,
                image_format=img_path.suffix.lower(),
                **kwargs,
            )
            self.add_record(record)

    def to_dataframe(self):
        """Convert manifest to pandas DataFrame."""
        if not HAS_PANDAS:
            raise ImportError("pandas is required for DataFrame operations. Install with: pip install pandas")
        if not self.records:
            return pd.DataFrame()
        data = [r.to_dict() for r in self.records]
        return pd.DataFrame(data)

    def save(self, filename: str = "master_manifest.parquet") -> Path:
        """Save manifest to parquet file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / filename
        df = self.to_dataframe()
        df.to_parquet(output_path, index=False)
        return output_path

    def save_csv(self, filename: str = "master_manifest.csv") -> Path:
        """Save manifest to CSV file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / filename
        df = self.to_dataframe()
        df.to_csv(output_path, index=False)
        return output_path

    def save_json(self, filename: str = "master_manifest.json") -> Path:
        """Save manifest to JSON file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / filename
        data = [r.to_dict() for r in self.records]
        output_path.write_text(json.dumps(data, indent=2, default=str))
        return output_path

    @classmethod
    def load_json(cls, path: Path) -> "ManifestBuilder":
        """Load a manifest previously written by ``save_json``.

        Raises UnknownSchemaVersionError if any record has no
        schema_version, a non-integer one, or one this code does not know
        how to read -- there is no silent fallback to "assume version 1".
        """
        with open(path, encoding="utf-8") as f:
            raw_records = json.load(f)
        builder = cls(output_dir=Path(path).parent)
        for raw in raw_records:
            check_schema_version(
                raw,
                schema_name="ManifestRecord",
                supported_versions=SUPPORTED_MANIFEST_SCHEMA_VERSIONS,
            )
            builder.add_record(ManifestRecord(**raw))
        return builder

    def validate(self) -> List[str]:
        """Validate manifest for completeness.

        Returns:
            List of validation errors. Empty list means valid.
        """
        errors = []

        if not self.records:
            errors.append("Manifest is empty")
            return errors

        # Check for duplicate record IDs
        record_ids = [r.record_id for r in self.records]
        duplicates = [rid for rid in record_ids if record_ids.count(rid) > 1]
        if duplicates:
            errors.append(f"Duplicate record IDs: {set(duplicates)}")

        # Check for missing required fields
        for record in self.records:
            if not record.image_path:
                errors.append(f"Record {record.record_id}: missing image_path")
            if not record.dataset_name:
                errors.append(f"Record {record.record_id}: missing dataset_name")

        return errors

    def get_summary(self) -> Dict[str, Any]:
        """Get manifest summary statistics."""
        if not self.records:
            return {"total_records": 0}

        # Compute summary without pandas
        datasets = list(set(r.dataset_name for r in self.records))
        splits = list(set(r.split for r in self.records if r.split))
        disease_labels = list(set(r.disease_label for r in self.records if r.disease_label))

        summary = {
            "total_records": len(self.records),
            "datasets": datasets,
            "splits": splits,
            "disease_labels": disease_labels,
        }
        return summary
