"""Authorized-weights acquisition policy for detector checkpoints.

The contract requires that any model weights the detector loads carry an
explicit source and integrity hash, rather than being trusted implicitly
because a filename looks right. This module provides that check as a
standalone, testable gate; it does not download or fetch anything itself.

No real pretrained weights are downloaded, read, or hashed by this module or
its tests -- every test here operates on small synthetic byte strings
standing in for a "weights file".
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


class UnauthorizedWeightsError(ValueError):
    """Raised when a weights file's source or hash cannot be verified."""


@dataclass(frozen=True)
class ApprovedWeightsSource:
    """One entry in the approved-weights registry.

    `sha256` is the expected hash of the weights file's bytes.
    `source` is a human-readable provenance string (e.g. a URL or
    "ultralytics-hub:yolo11n.pt") -- recorded, not fetched, by this module.
    """
    name: str
    sha256: str
    source: str


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 of a file's bytes, streaming to bound memory use."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights_provenance(
    path: Path,
    *,
    approved_sources: Sequence[ApprovedWeightsSource],
    declared_name: Optional[str] = None,
) -> ApprovedWeightsSource:
    """Verify a weights file's hash against an approved-sources registry.

    Args:
        path: Path to the weights file on disk.
        approved_sources: The registry of hashes/sources that have been
            explicitly authorized (e.g. by a human reviewer recorded in
            `docs/DECISIONS.md`), never auto-populated from a download.
        declared_name: If given, the matched entry's `name` must equal this
            (catches a file that hashes to an approved entry under a
            different, misleading declared identity).

    Returns:
        The matching `ApprovedWeightsSource`.

    Raises:
        UnauthorizedWeightsError: If the file's hash matches no approved
            entry, or matches one under a different declared name.
    """
    if not path.exists():
        raise UnauthorizedWeightsError(f"Weights file does not exist: {path}")

    actual_hash = compute_file_sha256(path)
    by_hash = {s.sha256: s for s in approved_sources}
    match = by_hash.get(actual_hash)
    if match is None:
        raise UnauthorizedWeightsError(
            f"Weights file at {path} (sha256={actual_hash}) does not match any "
            f"approved-source entry. Model weights must be explicitly authorized "
            f"with a recorded source and hash before use."
        )
    if declared_name is not None and match.name != declared_name:
        raise UnauthorizedWeightsError(
            f"Weights file at {path} matches approved entry '{match.name}' by hash, "
            f"but was declared as '{declared_name}'. Refusing to proceed on a "
            f"name/hash mismatch."
        )
    return match
