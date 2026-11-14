"""Tests for the real-layout dataset adapters (synthetic fixtures only).

Each fixture recreates a dataset's on-disk *layout* with tiny generated
images; no real medical imagery is used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mem.data.adapters import (
    ALLIDB1Adapter,
    ALLIDB2Adapter,
    AMLLMUAdapter,
    CNMCAdapter,
    MLLHelmholtzAdapter,
    TXLPBCAdapter,
    WBCAttAdapter,
    ZenodoCellTypesAdapter,
    get_adapter,
    list_adapters,
)
from mem.data.manifest import ManifestRecord


def _img(path: Path, value: int = 128, size: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size, size, 3), value, dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _notes(rec):
    return json.loads(rec["notes"])


def _assert_manifest_compatible(records):
    for r in records:
        ManifestRecord(**r)  # raises on schema mismatch


# ─── AML-LMU ─────────────────────────────────────────────────────────────────

class TestAMLLMU:
    def test_valid_layout(self, tmp_path):
        _img(tmp_path / "BAS" / "BAS_0001.tiff")
        _img(tmp_path / "MYO" / "MYO_0002.tiff")
        a = AMLLMUAdapter(tmp_path)
        assert a.validate() == []
        recs = a.load_records()
        assert {r["cell_type_label"] for r in recs} == {"BAS", "MYO"}
        assert all(r["patient_id"] is None for r in recs)  # release has no patient ids
        assert all(r["record_id"].startswith("aml_lmu:") for r in recs)
        assert all(r.get("disease_label") is None for r in recs)
        _assert_manifest_compatible(recs)

    def test_unknown_folder_rejected_not_defaulted(self, tmp_path):
        _img(tmp_path / "BAS" / "BAS_0001.tiff")
        _img(tmp_path / "XYZ" / "XYZ_0001.tiff")
        a = AMLLMUAdapter(tmp_path)
        recs = a.load_records()
        assert len(recs) == 1
        assert len(a.rejected) == 1 and "unknown class folder" in a.rejected[0]["reason"]

    def test_misfiled_image_rejected(self, tmp_path):
        _img(tmp_path / "BAS" / "BAS_0001.tiff")
        _img(tmp_path / "BAS" / "EOS_0001.tiff")
        a = AMLLMUAdapter(tmp_path)
        assert len(a.load_records()) == 1
        assert len(a.rejected) == 1

    def test_missing_dir(self, tmp_path):
        assert AMLLMUAdapter(tmp_path / "nope").validate()


# ─── C-NMC ───────────────────────────────────────────────────────────────────

class TestCNMC:
    def _make(self, root):
        t = root / "C-NMC_training_data"
        _img(t / "fold_0" / "all" / "UID_11_10_1_all.bmp")
        _img(t / "fold_0" / "all" / "UID_11_10_2_all.bmp")
        _img(t / "fold_1" / "hem" / "UID_H49_35_1_hem.bmp")
        _img(root / "C-NMC_test_final_phase_data" / "1.bmp")
        _img(root / "C-NMC_test_prelim_phase_data" / "2.bmp")

    def test_patient_and_parent_ids(self, tmp_path):
        self._make(tmp_path)
        a = CNMCAdapter(tmp_path)
        assert a.validate() == []
        recs = {r["record_id"]: r for r in a.load_records()}
        assert len(recs) == 3  # test-phase folders not ingested
        r = recs["cnmc:UID_11_10_1_all"]
        assert r["patient_id"] == "cnmc:11"
        assert r["parent_image_id"] == "cnmc:11_10"
        assert r["blast_label"] == "all"
        assert recs["cnmc:UID_H49_35_1_hem"]["patient_id"] == "cnmc:H49"
        assert _notes(r)["official_split"] == "fold_0"
        assert r.get("split", "") == ""  # official fold is not the MEM split
        _assert_manifest_compatible(recs.values())

    def test_label_conflict_rejected(self, tmp_path):
        _img(tmp_path / "C-NMC_training_data" / "fold_0" / "hem" / "UID_12_1_1_all.bmp")
        a = CNMCAdapter(tmp_path)
        assert a.load_records() == []
        assert "label conflict" in a.rejected[0]["reason"]

    def test_lowercase_donor_prefix_kept_verbatim(self, tmp_path):
        # Real release contains UID_h3_* (lowercase); must be accepted, not renamed.
        _img(tmp_path / "C-NMC_training_data" / "fold_2" / "hem" / "UID_h3_10_1_hem.bmp")
        recs = CNMCAdapter(tmp_path).load_records()
        assert len(recs) == 1 and recs[0]["patient_id"] == "cnmc:h3"

    def test_bad_name_rejected(self, tmp_path):
        _img(tmp_path / "C-NMC_training_data" / "fold_0" / "all" / "cell.bmp")
        a = CNMCAdapter(tmp_path)
        assert a.load_records() == [] and len(a.rejected) == 1


# ─── ALL-IDB ─────────────────────────────────────────────────────────────────

class TestALLIDB:
    def test_idb1_image_level_label_and_centroids(self, tmp_path):
        _img(tmp_path / "im" / "Im001_1.jpg")
        _img(tmp_path / "im" / "Im002_0.jpg")
        (tmp_path / "xyc").mkdir()
        (tmp_path / "xyc" / "Im001_1.xyc").write_text("886\t726\n796\t653\n")
        (tmp_path / "xyc" / "Im002_0.xyc").write_text("")
        a = ALLIDB1Adapter(tmp_path)
        assert a.validate() == []
        recs = {r["record_id"]: r for r in a.load_records()}
        assert recs["allidb1:Im001_1"]["blast_label"] == "image_contains_blast"
        assert recs["allidb1:Im002_0"]["blast_label"] == "image_no_blast"
        assert _notes(recs["allidb1:Im001_1"])["n_blast_centroids"] == 2
        assert all(r["is_full_field"] and r["patient_id"] is None for r in recs.values())
        _assert_manifest_compatible(recs.values())

    def test_idb1_bad_flag_rejected(self, tmp_path):
        _img(tmp_path / "im" / "Im003_7.jpg")
        a = ALLIDB1Adapter(tmp_path)
        assert a.load_records() == [] and len(a.rejected) == 1

    def test_idb1_malformed_centroids_rejected(self, tmp_path):
        _img(tmp_path / "im" / "Im001_1.jpg")
        (tmp_path / "xyc").mkdir()
        (tmp_path / "xyc" / "Im001_1.xyc").write_text("1 2 3\n")
        a = ALLIDB1Adapter(tmp_path)
        assert a.load_records() == [] and "centroid" in a.rejected[0]["reason"]

    def test_idb2_crop_label(self, tmp_path):
        _img(tmp_path / "img" / "Im001_1.tif")
        _img(tmp_path / "img" / "Im131_0.tif")
        recs = {r["record_id"]: r for r in ALLIDB2Adapter(tmp_path).load_records()}
        assert recs["allidb2:Im001_1"]["blast_label"] == "blast"
        assert recs["allidb2:Im131_0"]["blast_label"] == "non_blast"
        assert all(r["is_cropped_cell"] for r in recs.values())


# ─── TXL-PBC ─────────────────────────────────────────────────────────────────

class TestTXLPBC:
    def _make(self, root):
        _img(root / "images" / "train" / "a.png")
        (root / "labels" / "train").mkdir(parents=True)
        (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.05 0.05\n1 0.2 0.2 0.05 0.05\n")
        _img(root / "images" / "test" / "b.png")
        (root / "labels" / "test").mkdir(parents=True)
        (root / "labels" / "test" / "b.txt").write_text("")  # zero boxes: allowed

    def test_boxes_and_official_split(self, tmp_path):
        self._make(tmp_path)
        a = TXLPBCAdapter(tmp_path)
        assert a.validate() == []
        recs = {r["record_id"]: r for r in a.load_records()}
        assert _notes(recs["txl_pbc:a"])["box_counts"] == {"WBC": 1, "RBC": 2, "Platelet": 0}
        assert _notes(recs["txl_pbc:b"])["box_counts"] == {"WBC": 0, "RBC": 0, "Platelet": 0}
        assert _notes(recs["txl_pbc:a"])["official_split"] == "train"
        assert recs["txl_pbc:a"].get("split", "") == ""
        assert json.loads(a.load_labels()["txl_pbc:a"])["RBC"] == 2
        _assert_manifest_compatible(recs.values())

    def test_missing_label_file_rejected(self, tmp_path):
        _img(tmp_path / "images" / "val" / "c.png")
        (tmp_path / "labels" / "val").mkdir(parents=True)
        a = TXLPBCAdapter(tmp_path)
        assert a.load_records() == [] and "missing" in a.rejected[0]["reason"]

    @pytest.mark.parametrize("line", ["5 0.5 0.5 0.1 0.1", "0 0.5 0.5 0.1", "0 1.5 0.5 0.1 0.1"])
    def test_invalid_label_rejected(self, tmp_path, line):
        _img(tmp_path / "images" / "train" / "d.png")
        (tmp_path / "labels" / "train").mkdir(parents=True)
        (tmp_path / "labels" / "train" / "d.txt").write_text(line + "\n")
        a = TXLPBCAdapter(tmp_path)
        assert a.load_records() == [] and "invalid label" in a.rejected[0]["reason"]


# ─── MLL-Helmholtz ───────────────────────────────────────────────────────────

class TestMLLHelmholtz:
    def _make(self, root):
        _img(root / "data" / "PML_RARA" / "YST" / "image_0.tif")
        _img(root / "data" / "control" / "AEC" / "image_0.tif")
        _img(root / "data" / "control" / "AEC" / "image_1.tif")

    def test_patient_level_entity_not_promoted(self, tmp_path):
        self._make(tmp_path)
        a = MLLHelmholtzAdapter(tmp_path)
        assert a.validate() == []
        recs = {r["record_id"]: r for r in a.load_records()}
        r = recs["mll_helmholtz:YST_image_0"]
        assert r["genetic_entity_label"] == "PML_RARA"
        assert r["patient_id"] == "mll_helmholtz:YST"
        assert r["annotation_confidence"] == "patient_level_entity_not_cell_level"
        assert all(x.get("blast_label") is None for x in recs.values())
        # same image name under different patients must not collide
        assert "mll_helmholtz:AEC_image_0" in recs
        _assert_manifest_compatible(recs.values())

    def test_incomplete_download_blocks(self, tmp_path):
        self._make(tmp_path)
        (tmp_path / "data" / "PML_RARA" / "YST" / "image_1.tif.partial").write_bytes(b"x")
        errors = MLLHelmholtzAdapter(tmp_path).validate()
        assert any("Incomplete download" in e for e in errors)
        # the partial file is never ingested as an image
        assert len(MLLHelmholtzAdapter(tmp_path).load_records()) == 3


# ─── Zenodo cell types ───────────────────────────────────────────────────────

class TestZenodo:
    def test_layout_and_macosx_ignored(self, tmp_path):
        _img(tmp_path / "basophil" / "basophil" / "basophil_0001.TIF")
        _img(tmp_path / "myeloblast" / "myeloblast" / "myeloblast_0001.TIF")
        (tmp_path / "basophil" / "__MACOSX").mkdir()
        (tmp_path / "basophil" / "__MACOSX" / "._basophil").write_bytes(b"junk")
        a = ZenodoCellTypesAdapter(tmp_path)
        assert a.validate() == []
        recs = a.load_records()
        assert {r["cell_type_label"] for r in recs} == {"basophil", "myeloblast"}
        assert a.rejected == []
        _assert_manifest_compatible(recs)

    def test_folder_mismatch_rejected(self, tmp_path):
        _img(tmp_path / "basophil" / "monocyte" / "x.TIF")
        a = ZenodoCellTypesAdapter(tmp_path)
        assert a.load_records() == [] and "mismatch" in a.rejected[0]["reason"]


# ─── Registry / fail-closed ──────────────────────────────────────────────────

def test_registry_includes_zenodo():
    assert "zenodo_cell_types" in list_adapters()
    assert isinstance(get_adapter("zenodo_cell_types", Path("."), None), ZenodoCellTypesAdapter)


def test_wbcatt_fails_closed(tmp_path):
    a = WBCAttAdapter(tmp_path)
    assert a.validate()
    with pytest.raises(NotImplementedError):
        a.load_records()


def test_load_views_consistent(tmp_path):
    _img(tmp_path / "BAS" / "BAS_0001.tiff")
    a = AMLLMUAdapter(tmp_path)
    assert list(a.load_labels()) == [r["record_id"] for r in a.load_records()]
    assert a.load_images() == [Path(r["image_path"]) for r in a.load_records()]
