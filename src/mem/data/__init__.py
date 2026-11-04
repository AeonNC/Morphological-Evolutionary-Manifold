"""Data module: adapters, manifest, source metadata, fingerprint."""
from mem.data.source_metadata import SourceMetadata, validate_source_metadata
from mem.data.manifest import ManifestBuilder, ManifestRecord
from mem.data.fingerprint import DatasetFingerprint, compute_dataset_fingerprint
from mem.data.adapters import get_adapter, list_adapters

__all__ = [
    "SourceMetadata",
    "validate_source_metadata",
    "ManifestBuilder",
    "ManifestRecord",
    "DatasetFingerprint",
    "compute_dataset_fingerprint",
    "get_adapter",
    "list_adapters",
]
