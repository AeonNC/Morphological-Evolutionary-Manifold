"""Source metadata schema and validation.

Every dataset must have a SOURCE_METADATA.json before entering any workflow.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, validator


class SourceMetadata(BaseModel):
    """Mandatory source metadata for every dataset."""

    # Required fields
    dataset_name: str = Field(..., description="Dataset name")
    dataset_version: str = Field(..., description="Dataset version")
    official_source_url: str = Field(..., description="Official source URL")
    source_verification_status: str = Field(..., description="Verification status")
    download_date: str = Field(..., description="Download date (ISO format)")
    license: str = Field(..., description="License name")
    access_requirements: str = Field(..., description="Access requirements")
    redistribution_terms: str = Field(..., description="Redistribution terms")
    citation_requirement: str = Field(..., description="Citation requirement")

    # Optional fields
    mirror_url_if_used: Optional[str] = None
    expected_image_count: Optional[int] = None
    observed_image_count: Optional[int] = None
    expected_label_count: Optional[int] = None
    observed_label_count: Optional[int] = None
    expected_subject_count: Optional[int] = None
    observed_subject_count: Optional[int] = None
    metadata_availability: str = "unknown"
    source_integrity_hash: Optional[str] = None
    known_limitations: List[str] = Field(default_factory=list)
    intended_MEM_use: str = ""
    prohibited_MEM_use: str = ""
    reviewer: str = ""
    approval_status: str = "PENDING"

    @validator("source_verification_status")
    def validate_verification_status(cls, v):
        allowed = ["PENDING", "VERIFIED", "REJECTED"]
        if v not in allowed:
            raise ValueError(f"source_verification_status must be one of {allowed}")
        return v

    @validator("approval_status")
    def validate_approval_status(cls, v):
        allowed = ["PENDING", "APPROVED", "REJECTED"]
        if v not in allowed:
            raise ValueError(f"approval_status must be one of {allowed}")
        return v

    def to_dict(self) -> dict:
        return self.model_dump()

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Path) -> None:
        """Save source metadata to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())

    @classmethod
    def load(cls, path: Path) -> "SourceMetadata":
        """Load source metadata from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)


def validate_source_metadata(metadata: SourceMetadata) -> List[str]:
    """Validate source metadata for completeness.

    Returns:
        List of validation errors. Empty list means valid.
    """
    errors = []

    # Check required fields
    if not metadata.dataset_name:
        errors.append("dataset_name is required")
    if not metadata.official_source_url:
        errors.append("official_source_url is required")
    if not metadata.license:
        errors.append("license is required")
    if not metadata.citation_requirement:
        errors.append("citation_requirement is required")

    # Check verification status
    if metadata.source_verification_status != "VERIFIED":
        errors.append(f"source_verification_status must be VERIFIED, got {metadata.source_verification_status}")

    # Check approval status
    if metadata.approval_status != "APPROVED":
        errors.append(f"approval_status must be APPROVED, got {metadata.approval_status}")

    # Check counts match
    if metadata.expected_image_count is not None and metadata.observed_image_count is not None:
        if metadata.expected_image_count != metadata.observed_image_count:
            errors.append(
                f"image count mismatch: expected {metadata.expected_image_count}, "
                f"observed {metadata.observed_image_count}"
            )

    if metadata.expected_label_count is not None and metadata.observed_label_count is not None:
        if metadata.expected_label_count != metadata.observed_label_count:
            errors.append(
                f"label count mismatch: expected {metadata.expected_label_count}, "
                f"observed {metadata.observed_label_count}"
            )

    return errors


# ─── Dataset-specific metadata templates ──────────────────────────────────────

TXL_PBC_METADATA = {
    "dataset_name": "TXL-PBC",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/txl-pbc",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Public",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "Full-field blood-cell detection, WBC/RBC/platelet localization, cell-patch extraction, detector robustness",
    "prohibited_MEM_use": "Leukemia diagnosis, blast detection, MRD, genomic inference",
}

WBCATT_METADATA = {
    "dataset_name": "WBCAtt",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/wbcatt",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Public",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "Fine-grained WBC morphology attributes, morphology pretraining, supervised contrastive learning, representation interpretability",
    "prohibited_MEM_use": "Leukemia diagnosis, MRD, molecular labels",
}

AML_LMU_METADATA = {
    "dataset_name": "AML-Cytomorphology_LMU",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/aml-lmu",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Public",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "AML versus non-malignant morphology, AML embedding learning, patient/subject-aware experiments, topology, rare-cell anomaly experiments",
    "prohibited_MEM_use": "Genomic inference",
}

CNMC_METADATA = {
    "dataset_name": "C-NMC 2019",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/c-nmc",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Public",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "ALL versus healthy classification, subject-aware splitting, ALL morphology representation, simulated low-prevalence ALL-cell detection",
    "prohibited_MEM_use": "Clinical MRD",
}

ALLIDB1_METADATA = {
    "dataset_name": "ALL-IDB1",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/allidb1",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Registration required",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "External ALL validation, full-smear/crop robustness, independent external test only after access, license, and relationship audit",
    "prohibited_MEM_use": "Cross-split leakage with ALL-IDB2",
}

ALLIDB2_METADATA = {
    "dataset_name": "ALL-IDB2",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/allidb2",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Registration required",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "External ALL validation, full-smear/crop robustness, independent external test only after access, license, and relationship audit",
    "prohibited_MEM_use": "Cross-split leakage with ALL-IDB1",
}

MLL_HELMHOLTZ_METADATA = {
    "dataset_name": "AML-Cytomorphology_MLL_Helmholtz",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/mll-helmholtz",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Access approval required",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "Morphology-associated classification of public AML genetic-entity labels, AML external generalization",
    "prohibited_MEM_use": "Generic mutation prediction",
}

MIXED_LEUKEMIA_METADATA = {
    "dataset_name": "Mixed_Leukemia_HPF",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/mixed-leukemia",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Case-by-case",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "Multi-class morphology (AML, ALL, CML, CLL, normal/reactive) only after official source verification, license verification, label-definition audit, duplicate/near-duplicate audit, patient/slide metadata audit, image-level versus cell-level label audit",
    "prohibited_MEM_use": "Unvalidated claims",
}

GENOMICS_METADATA = {
    "dataset_name": "Public_Genomics_Biology",
    "dataset_version": "1.0",
    "official_source_url": "https://example.com/genomics",  # TODO: Update with real URL
    "source_verification_status": "PENDING",
    "download_date": "",
    "license": "TBD",
    "access_requirements": "Public",
    "redistribution_terms": "TBD",
    "citation_requirement": "TBD",
    "intended_MEM_use": "Cohort-level biological priors (TCGA-LAML/GDC, GEO, cBioPortal, MSigDB, COSMIC, curated literature tables)",
    "prohibited_MEM_use": "Patient-specific mutations from unpaired public image and omics data",
}
