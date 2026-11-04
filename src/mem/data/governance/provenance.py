from pydantic import BaseModel, HttpUrl, Field
from typing import Optional, List
import json
from pathlib import Path
import hashlib

class SourceMetadata(BaseModel):
    dataset_name: str
    dataset_version: str
    official_source_url: HttpUrl
    mirror_url_if_used: Optional[HttpUrl] = None
    source_verification_status: str # "verified" | "pending" | "failed"
    download_date: str
    license: str
    access_requirements: str
    redistribution_terms: str
    citation_requirement: str
    expected_image_count: int
    observed_image_count: int
    expected_label_count: Optional[int] = None
    observed_label_count: Optional[int] = None
    expected_subject_count: Optional[int] = None
    observed_subject_count: Optional[int] = None
    metadata_availability: str
    source_integrity_hash: str
    known_limitations: str
    intended_MEM_use: str
    prohibited_MEM_use: str
    reviewer: str
    approval_status: str # "approved" | "rejected" | "pending"

def verify_dataset_integrity(file_path: Path, expected_hash: str) -> bool:
    """Verify file SHA-256 integrity."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest() == expected_hash

def validate_source_metadata(metadata_path: Path):
    """Validates the SOURCE_METADATA.json against the Pydantic schema."""
    with open(metadata_path, 'r') as f:
        data = json.load(f)

    try:
        meta = SourceMetadata(**data)
        if meta.approval_status != "approved":
            return False, f"Dataset {meta.dataset_name} is not approved (Status: {meta.approval_status})"
        return True, "Provenance verified."
    except Exception as e:
        return False, f"Schema validation failed: {str(e)}"
