"""Shared schema-version policy for MEM's typed, persisted contracts.

Every persisted contract (run manifest, split lock, checkpoint
metadata, embedding index, artifact inventory, ...) records which
version of its own on-disk shape it was written with, as an explicit
``schema_version`` field — never inferred from file layout, and never
defaulted silently when the version on disk is absent or unrecognized.

This module centralizes the comparison/rejection policy so every
contract applies it the same way instead of re-implementing version
parsing per schema.
"""
from __future__ import annotations


class UnknownSchemaVersionError(ValueError):
    """Raised when a loaded record's schema_version is missing, not a
    recognized integer, or newer than the versions this code knows how
    to read (forward-compatibility is not assumed)."""


def check_schema_version(
    data: dict,
    *,
    schema_name: str,
    supported_versions: tuple[int, ...],
) -> int:
    """Validate ``data["schema_version"]`` against ``supported_versions``.

    Args:
        data: the raw (e.g. json.load'ed) record about to be
            deserialized into a typed object.
        schema_name: human-readable name used in the error message
            (e.g. "RunManifest", "SplitLock").
        supported_versions: the schema versions this code can read.

    Returns:
        The validated integer schema version.

    Raises:
        UnknownSchemaVersionError: if the field is missing, not an
            int, or not in ``supported_versions``. This is deliberately
            a hard failure — there is no silent fallback to "assume
            the latest version" or "assume version 1".
    """
    if "schema_version" not in data:
        raise UnknownSchemaVersionError(
            f"{schema_name} record has no schema_version field; refusing "
            f"to guess. Supported versions: {supported_versions}."
        )
    version = data["schema_version"]
    if not isinstance(version, int) or isinstance(version, bool):
        raise UnknownSchemaVersionError(
            f"{schema_name} record has a non-integer schema_version "
            f"({version!r}); supported versions: {supported_versions}."
        )
    if version not in supported_versions:
        raise UnknownSchemaVersionError(
            f"{schema_name} record has schema_version={version}, which this "
            f"code does not support (supported: {supported_versions}). "
            "Upgrade the reader or migrate the record before loading it."
        )
    return version
