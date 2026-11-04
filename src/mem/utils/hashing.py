"""Hashing utilities for artifact integrity verification."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union


def sha256_text(text: str) -> str:
    """Compute SHA256 hash of text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(filepath: Union[str, Path], chunk_size: int = 8192) -> str:
    """Compute SHA256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA256 hash of bytes."""
    return hashlib.sha256(data).hexdigest()


def verify_hash(data: str, expected_hash: str) -> bool:
    """Verify that data matches expected hash."""
    return sha256_text(data) == expected_hash


def verify_file_hash(filepath: Union[str, Path], expected_hash: str) -> bool:
    """Verify that file matches expected hash."""
    return sha256_file(filepath) == expected_hash
