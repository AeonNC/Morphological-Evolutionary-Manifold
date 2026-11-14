"""Tests for the shared schema-version policy and its use in
RunManifest / SplitLock.

Covers the Stage 1 contract's required "unknown schema version" test
category: loading a record with no schema_version, a malformed one,
or a future/unrecognized one must raise an actionable error rather
than silently defaulting.
"""
from __future__ import annotations

import json

import pytest

from mem.governance.run_manifest import RunManifest
from mem.governance.schema_versioning import (
    UnknownSchemaVersionError,
    check_schema_version,
)
from mem.governance.split_lock import SplitLock
from mem.data.manifest import ManifestBuilder, ManifestRecord


class TestCheckSchemaVersion:
    def test_accepts_supported_version(self):
        version = check_schema_version(
            {"schema_version": 1}, schema_name="X", supported_versions=(1,)
        )
        assert version == 1

    def test_rejects_missing_field(self):
        with pytest.raises(UnknownSchemaVersionError):
            check_schema_version({}, schema_name="X", supported_versions=(1,))

    def test_rejects_non_integer_version(self):
        with pytest.raises(UnknownSchemaVersionError):
            check_schema_version(
                {"schema_version": "1"}, schema_name="X", supported_versions=(1,)
            )

    def test_rejects_bool_version(self):
        # bool is a subclass of int in Python; must be explicitly rejected.
        with pytest.raises(UnknownSchemaVersionError):
            check_schema_version(
                {"schema_version": True}, schema_name="X", supported_versions=(1,)
            )

    def test_rejects_unrecognized_future_version(self):
        with pytest.raises(UnknownSchemaVersionError):
            check_schema_version(
                {"schema_version": 999}, schema_name="X", supported_versions=(1,)
            )

    def test_does_not_silently_fall_back_to_version_1(self):
        """A missing/unknown version must never be treated as if it
        were version 1 -- it must raise, not default."""
        with pytest.raises(UnknownSchemaVersionError):
            check_schema_version(
                {"schema_version": None}, schema_name="X", supported_versions=(1,)
            )


class TestRunManifestSchemaVersion:
    def test_round_trip_preserves_schema_version(self, tmp_path):
        manifest = RunManifest(run_id="r1", stage="s1")
        path = tmp_path / "manifest.json"
        manifest.save(path)
        loaded = RunManifest.load(path)
        assert loaded.schema_version == 1

    def test_load_rejects_missing_schema_version(self, tmp_path):
        path = tmp_path / "manifest.json"
        data = RunManifest(run_id="r1", stage="s1").to_dict()
        del data["schema_version"]
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(UnknownSchemaVersionError):
            RunManifest.load(path)

    def test_load_rejects_future_schema_version(self, tmp_path):
        path = tmp_path / "manifest.json"
        data = RunManifest(run_id="r1", stage="s1").to_dict()
        data["schema_version"] = 999
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(UnknownSchemaVersionError):
            RunManifest.load(path)


class TestSplitLockSchemaVersion:
    def test_round_trip_preserves_schema_version(self, tmp_path):
        lock = SplitLock(manifest_hash="abc")
        lock.lock()
        path = tmp_path / "split_lock.json"
        lock.save(path)
        loaded = SplitLock.load(path)
        assert loaded.schema_version == 1

    def test_load_rejects_unknown_schema_version(self, tmp_path):
        path = tmp_path / "split_lock.json"
        lock = SplitLock(manifest_hash="abc")
        lock.lock()
        data = lock.to_dict()
        data["schema_version"] = "not-an-int"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(UnknownSchemaVersionError):
            SplitLock.load(path)


class TestManifestRecordSchemaVersion:
    """Stage 2: ManifestRecord was flagged in KNOWN_ISSUES #11 as missing
    schema_version entirely; this covers the fix."""

    def test_round_trip_preserves_schema_version(self, tmp_path):
        builder = ManifestBuilder(output_dir=tmp_path)
        builder.add_record(ManifestRecord(
            record_id="r1", dataset_name="d", dataset_version="1.0", image_path="x.png",
        ))
        path = builder.save_json()
        loaded = ManifestBuilder.load_json(path)
        assert loaded.records[0].schema_version == 1

    def test_load_rejects_missing_schema_version(self, tmp_path):
        path = tmp_path / "master_manifest.json"
        path.write_text(json.dumps([
            {"record_id": "r1", "dataset_name": "d", "dataset_version": "1.0", "image_path": "x.png"},
        ]), encoding="utf-8")
        with pytest.raises(UnknownSchemaVersionError):
            ManifestBuilder.load_json(path)

    def test_load_rejects_unknown_schema_version(self, tmp_path):
        path = tmp_path / "master_manifest.json"
        path.write_text(json.dumps([
            {
                "record_id": "r1", "dataset_name": "d", "dataset_version": "1.0",
                "image_path": "x.png", "schema_version": 999,
            },
        ]), encoding="utf-8")
        with pytest.raises(UnknownSchemaVersionError):
            ManifestBuilder.load_json(path)
