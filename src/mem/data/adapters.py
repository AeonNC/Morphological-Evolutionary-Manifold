"""Dataset adapters for D1-D8.

Each adapter reads one dataset's *on-disk layout as actually distributed*
(verified against the archives in the project's dataset store on
2026-11-14) and produces manifest-ready record dictionaries.

Adapter rules (Shared Project Contract, DATASETS AND ROLES / ADAPTER RULES):

* Original labels are retained verbatim (``cell_type_label`` etc. hold the
  dataset's own code). Mapping to MEM task labels is a separate, versioned,
  reviewed step - adapters never remap.
* Unknown / unparseable labels are *rejected* (recorded in
  ``adapter.rejected`` with a reason) - never turned into a negative class.
* Patient-level diagnosis is never promoted to a cell-level label. Where a
  dataset only provides a patient-level entity (MLL-Helmholtz), it is stored
  in ``genetic_entity_label`` with ``annotation_confidence`` saying so, and
  ``blast_label`` stays ``None``.
* Group identifiers are namespaced by dataset (``"cnmc:H49"``), and are
  ``None`` when the release does not provide them - never invented.
* Official partitions are preserved as metadata (``official_split``) and
  are *not* written into the MEM ``split`` field; split assignment happens
  only in the split-locking stage.

Records do not contain hashes or image sizes: those are computed by the
manifest build step, which reads the files.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mem.data.source_metadata import SourceMetadata, validate_source_metadata

ADAPTER_VERSION = "2026-11-14.1"

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
# Files that are download-tool leftovers, not data.
_INCOMPLETE_DOWNLOAD_SUFFIXES = (".partial", ".aspera-ckpt")
_EXPLICIT_NULL_FIELDS = (
    "patient_id", "subject_id", "specimen_id", "slide_id", "field_id",
    "cell_id", "parent_image_id",
    "cell_type_label", "disease_label", "leukemia_category", "blast_label",
    "genetic_entity_label", "mutation_label", "fusion_label",
)


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS and not _is_os_junk(path)


def _is_os_junk(path: Path) -> bool:
    """macOS resource forks / metadata folders shipped inside some archives."""
    return "__MACOSX" in path.parts or path.name.startswith("._") or path.name == ".DS_Store"


def _rglob_images(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*") if _is_image(p))


class DatasetAdapter(ABC):
    """Base class for dataset adapters.

    Subclasses implement :meth:`validate` and :meth:`load_records`.
    ``load_images`` and ``load_labels`` are derived from the records, so the
    three views can never disagree.
    """

    #: Short dataset identifier used as the record-ID namespace.
    dataset_name: str = ""

    def __init__(self, data_dir: Path, metadata: Optional[SourceMetadata] = None) -> None:
        self.data_dir = Path(data_dir)
        self.metadata = metadata
        self._validated = False
        #: Files seen but not turned into records, with the reason.
        self.rejected: List[Dict[str, str]] = []

    # ── interface ────────────────────────────────────────────────────────
    @abstractmethod
    def validate(self) -> List[str]:
        """Validate dataset structure. Empty list means valid (blocking errors only)."""

    @abstractmethod
    def load_records(self) -> List[Dict[str, Any]]:
        """Return manifest-ready record dicts (``ManifestRecord`` kwargs, no hashes)."""

    #: Which record field ``load_labels`` reports for this dataset.
    primary_label_field: str = "cell_type_label"

    def load_images(self) -> List[Path]:
        """Image paths for all accepted records."""
        return [Path(r["image_path"]) for r in self.load_records()]

    def load_labels(self) -> Dict[str, Optional[str]]:
        """``record_id -> original primary label`` for all accepted records."""
        return {r["record_id"]: r.get(self.primary_label_field) for r in self.load_records()}

    def is_valid(self) -> bool:
        """Check if dataset is valid."""
        return len(self.validate()) == 0

    def validate_metadata(self) -> List[str]:
        """Validate source metadata."""
        if self.metadata is None:
            return ["No source metadata supplied"]
        return validate_source_metadata(self.metadata)

    # ── helpers ──────────────────────────────────────────────────────────
    def _missing_dir_errors(self, *required: str) -> List[str]:
        if not self.data_dir.exists():
            return [f"Data directory not found: {self.data_dir}"]
        return [
            f"Expected sub-path not found: {self.data_dir / r}"
            for r in required
            if not (self.data_dir / r).exists()
        ]

    def _reject(self, path: Path, reason: str) -> None:
        self.rejected.append({"path": str(path), "reason": reason})

    def _ns(self, value: Optional[str]) -> Optional[str]:
        """Namespace a group identifier by dataset; ``None`` stays ``None``."""
        return None if value is None else f"{self.dataset_name}:{value}"

    def _base_record(self, path: Path, local_id: str, **fields: Any) -> Dict[str, Any]:
        rel = path.relative_to(self.data_dir).as_posix()
        extra = fields.pop("extra", None) or {}
        extra.setdefault("relative_path", rel)
        extra.setdefault("adapter_version", ADAPTER_VERSION)
        record: Dict[str, Any] = {
            "record_id": f"{self.dataset_name}:{local_id}",
            "dataset_name": self.dataset_name,
            "dataset_version": (
                self.metadata.dataset_version if self.metadata is not None else "UNKNOWN"
            ),
            "image_path": str(path),
            "original_file_id": rel,
            "image_format": path.suffix.lower(),
            "notes": json.dumps(extra, sort_keys=True),
            # Explicit nulls: unknown grouping/labels are None, never "" or a guess.
            **{k: None for k in _EXPLICIT_NULL_FIELDS},
        }
        if self.metadata is not None:
            record["source_url"] = self.metadata.official_source_url
            record["license"] = self.metadata.license
            record["download_date"] = self.metadata.download_date
        record.update(fields)
        return record

    def _incomplete_download_files(self) -> List[Path]:
        if not self.data_dir.exists():
            return []
        return sorted(
            p for p in self.data_dir.rglob("*")
            if p.is_file() and p.name.endswith(_INCOMPLETE_DOWNLOAD_SUFFIXES)
        )


# ─── D1: TXL-PBC (detection: WBC / RBC / platelet boxes) ─────────────────────

TXL_PBC_CLASSES = {0: "WBC", 1: "RBC", 2: "Platelet"}


class TXLPBCAdapter(DatasetAdapter):
    """TXL-PBC (D1). Layout: ``images/{train,val,test}/*.png`` with YOLO
    ``labels/{split}/<stem>.txt`` (``class xc yc w h``, normalised).

    Class ids are taken from the shipped ``classes.txt``
    (0 WBC, 1 RBC, 2 Platelet); these are blood-cell *types*, not disease.
    An empty label file is an image with zero boxes, which is recorded, not
    rejected. A missing label file or an unknown class id rejects the image.

    ``data_dir`` is the folder containing ``images/`` and ``labels/``.
    No patient or slide identifiers exist in the release; the four upstream
    sources (BCCD, BCDD, PBC, Raabin-WBC) mean overlap with PBC/WBCAtt must
    be audited before cross-dataset evaluation.
    """

    dataset_name = "txl_pbc"
    SPLITS = ("train", "val", "test")

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors("images", "labels")
        if errors:
            return errors
        if not any(_rglob_images(self.data_dir / "images")):
            errors.append("No images found under images/")
        return errors

    def load_detection_labels(self, label_path: Path) -> List[Tuple[int, float, float, float, float]]:
        """Parse one YOLO label file. Raises ``ValueError`` on malformed lines
        or class ids not in :data:`TXL_PBC_CLASSES`."""
        boxes: List[Tuple[int, float, float, float, float]] = []
        for line_no, line in enumerate(label_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{label_path.name}:{line_no}: expected 5 fields, got {len(parts)}")
            cls = int(parts[0])
            if cls not in TXL_PBC_CLASSES:
                raise ValueError(f"{label_path.name}:{line_no}: unknown class id {cls}")
            xc, yc, w, h = (float(v) for v in parts[1:])
            if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)):
                raise ValueError(f"{label_path.name}:{line_no}: coordinates outside [0, 1]")
            boxes.append((cls, xc, yc, w, h))
        return boxes

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        for split in self.SPLITS:
            img_dir = self.data_dir / "images" / split
            if not img_dir.exists():
                continue
            for img in _rglob_images(img_dir):
                label_path = self.data_dir / "labels" / split / f"{img.stem}.txt"
                if not label_path.exists():
                    self._reject(img, "missing YOLO label file")
                    continue
                try:
                    boxes = self.load_detection_labels(label_path)
                except ValueError as exc:
                    self._reject(img, f"invalid label file: {exc}")
                    continue
                counts = {name: 0 for name in TXL_PBC_CLASSES.values()}
                for b in boxes:
                    counts[TXL_PBC_CLASSES[b[0]]] += 1
                records.append(self._base_record(
                    img, img.stem,
                    is_full_field=True,
                    annotation_confidence="dataset_reannotated_boxes",
                    extra={"official_split": split, "box_counts": counts,
                           "label_path": label_path.relative_to(self.data_dir).as_posix()},
                ))
        return records

    def load_labels(self) -> Dict[str, Optional[str]]:
        """``record_id -> JSON box counts per class`` (detection labels are boxes,
        not a single class; use :meth:`load_detection_labels` for the boxes)."""
        return {
            r["record_id"]: json.dumps(json.loads(r["notes"])["box_counts"], sort_keys=True)
            for r in self.load_records()
        }


# ─── D2: WBCAtt (not present in the project's dataset store) ─────────────────

class WBCAttAdapter(DatasetAdapter):
    """WBCAtt (D2). Not yet obtained; attribute labels need their own
    task-specific schema. Fails closed until implemented against real files."""

    dataset_name = "wbcatt"

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors()
        if not errors:
            errors.append("WBCAtt adapter not implemented: attribute schema must be built from the real release")
        return errors

    def load_records(self) -> List[Dict[str, Any]]:
        raise NotImplementedError("WBCAtt adapter not implemented (dataset not obtained)")


# ─── D3: AML-Cytomorphology_LMU ──────────────────────────────────────────────

AML_LMU_CLASSES = frozenset({
    "BAS", "EBO", "EOS", "KSC", "LYA", "LYT", "MMZ", "MOB",
    "MON", "MYB", "MYO", "NGB", "NGS", "PMB", "PMO",
})


class AMLLMUAdapter(DatasetAdapter):
    """AML-Cytomorphology_LMU (D3). Layout: ``<CODE>/<CODE>_NNNN.tiff`` with
    15 class-code folders. Labels are single-cell morphology codes.

    The release ships **no patient identifiers**, so ``patient_id`` is
    ``None`` and any split is image-level only (reduced assurance).
    Patient diagnosis is not part of the per-cell label.
    """

    dataset_name = "aml_lmu"
    _NAME = re.compile(r"^(?P<code>[A-Z]{3})_(?P<idx>\d+)$")

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors()
        if errors:
            return errors
        found = {p.name for p in self.data_dir.iterdir() if p.is_dir()}
        if not (found & AML_LMU_CLASSES):
            errors.append(f"No known LMU class folders found in {self.data_dir}")
        return errors

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        for img in _rglob_images(self.data_dir):
            folder = img.parent.name
            m = self._NAME.match(img.stem)
            if folder not in AML_LMU_CLASSES:
                self._reject(img, f"unknown class folder {folder!r}")
                continue
            if m is None or m.group("code") != folder:
                self._reject(img, "filename does not match <CODE>_NNNN in its class folder")
                continue
            records.append(self._base_record(
                img, img.stem,
                cell_type_label=folder,
                is_cropped_cell=True,
                annotation_confidence="dataset_expert_single_cell_label",
            ))
        return records


# ─── D4: C-NMC 2019 ──────────────────────────────────────────────────────────

class CNMCAdapter(DatasetAdapter):
    """C-NMC 2019 (D4). Labeled layout:
    ``C-NMC_training_data/fold_{0,1,2}/{all,hem}/UID_<pid>_<img>_<cell>_<all|hem>.bmp``.

    ``blast_label`` holds the dataset's own per-cell label (``all``/``hem``);
    the suffix must agree with the folder or the file is rejected.
    Patient ids are namespaced (``cnmc:H49``); the source image within a
    patient becomes ``parent_image_id``. The official fold is kept as
    ``official_split``. The unlabeled test-phase folders are not ingested
    (the preliminary-phase label CSV exists but is excluded by default to
    keep the official held-out set out of development).
    """

    dataset_name = "cnmc"
    primary_label_field = "blast_label"
    # The release spells one healthy donor's prefix in lowercase ("UID_h3_...";
    # no "H3" exists), so both cases are accepted and the id is kept verbatim.
    _NAME = re.compile(r"^UID_(?P<pid>[Hh]?\d+)_(?P<img>\d+)_(?P<cell>\d+)_(?P<lab>all|hem)$")

    def _train_root(self) -> Path:
        return self.data_dir / "C-NMC_training_data"

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors("C-NMC_training_data")
        if errors:
            return errors
        folds = sorted(p.name for p in self._train_root().glob("fold_*") if p.is_dir())
        if not folds:
            errors.append("No fold_* folders under C-NMC_training_data")
        return errors

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        for img in _rglob_images(self._train_root()):
            label_dir = img.parent.name
            fold_dir = img.parent.parent.name
            m = self._NAME.match(img.stem)
            if label_dir not in ("all", "hem") or not fold_dir.startswith("fold_"):
                self._reject(img, "file outside fold_*/{all,hem}/")
                continue
            if m is None:
                self._reject(img, "filename does not match UID_<pid>_<img>_<cell>_<all|hem>")
                continue
            if m.group("lab") != label_dir:
                self._reject(img, f"label conflict: suffix {m.group('lab')!r} in folder {label_dir!r}")
                continue
            pid = m.group("pid")
            records.append(self._base_record(
                img, img.stem,
                patient_id=self._ns(pid),
                subject_id=self._ns(pid),
                parent_image_id=self._ns(f"{pid}_{m.group('img')}"),
                cell_id=self._ns(img.stem),
                blast_label=label_dir,
                is_cropped_cell=True,
                annotation_confidence="dataset_documented_per_cell_label",
                extra={"official_split": fold_dir},
            ))
        return records


# ─── D5: ALL-IDB1 / ALL-IDB2 ─────────────────────────────────────────────────

_ALLIDB_NAME = re.compile(r"^Im(?P<n>\d{3})_(?P<y>\d)$")


class ALLIDB1Adapter(DatasetAdapter):
    """ALL-IDB1 (D5, external evaluation only). Layout: ``im/ImXXX_Y.jpg``
    plus ``xyc/ImXXX_Y.xyc`` blast-centroid files.

    Per the shipped readme, ``Y`` = 1 if at least one blast is present in the
    field image, 0 otherwise. That is an **image-level** label stored in
    ``blast_label`` as ``"image_contains_blast"`` / ``"image_no_blast"``;
    it is not a label for every cell in the image. No patient ids exist.
    """

    dataset_name = "allidb1"
    primary_label_field = "blast_label"

    def validate(self) -> List[str]:
        return self._missing_dir_errors("im")

    def load_blast_centroids(self, xyc_path: Path) -> List[Tuple[int, int]]:
        """Parse an ``.xyc`` file (tab/space separated ``x y`` per line)."""
        pts = []
        for line_no, line in enumerate(xyc_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"{xyc_path.name}:{line_no}: expected 2 fields")
            pts.append((int(parts[0]), int(parts[1])))
        return pts

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        for img in _rglob_images(self.data_dir / "im"):
            m = _ALLIDB_NAME.match(img.stem)
            if m is None or m.group("y") not in ("0", "1"):
                self._reject(img, "filename does not match ImXXX_Y with Y in {0,1}")
                continue
            xyc = self.data_dir / "xyc" / f"{img.stem}.xyc"
            centroids: Optional[List[Tuple[int, int]]] = None
            if xyc.exists():
                try:
                    centroids = self.load_blast_centroids(xyc)
                except ValueError as exc:
                    self._reject(img, f"invalid centroid file: {exc}")
                    continue
            y = m.group("y")
            records.append(self._base_record(
                img, img.stem,
                blast_label="image_contains_blast" if y == "1" else "image_no_blast",
                is_full_field=True,
                annotation_confidence="dataset_documented_image_level_label",
                extra={"n_blast_centroids": None if centroids is None else len(centroids),
                       "centroid_file_present": xyc.exists()},
            ))
        return records


class ALLIDB2Adapter(DatasetAdapter):
    """ALL-IDB2 (D5, external evaluation only). Layout: ``img/ImXXX_Y.tif``;
    ``Y`` = 1 if the *centre* cell is a blast (per the shipped readme).
    Stored as a per-crop label in ``blast_label`` (``"blast"``/``"non_blast"``).

    The crops may derive from ALL-IDB1 field images; until that ancestry is
    audited, both must be treated as potentially overlapping.
    """

    dataset_name = "allidb2"
    primary_label_field = "blast_label"

    def validate(self) -> List[str]:
        return self._missing_dir_errors("img")

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        for img in _rglob_images(self.data_dir / "img"):
            m = _ALLIDB_NAME.match(img.stem)
            if m is None or m.group("y") not in ("0", "1"):
                self._reject(img, "filename does not match ImXXX_Y with Y in {0,1}")
                continue
            records.append(self._base_record(
                img, img.stem,
                blast_label="blast" if m.group("y") == "1" else "non_blast",
                is_cropped_cell=True,
                annotation_confidence="dataset_documented_per_crop_annotation",
                extra={"possible_ancestry": "ALL-IDB1 field images (unaudited)"},
            ))
        return records


# ─── D6: AML-Cytomorphology_MLL_Helmholtz ────────────────────────────────────

class MLLHelmholtzAdapter(DatasetAdapter):
    """AML-Cytomorphology_MLL_Helmholtz (D6). Layout:
    ``data/<entity>/<patient_code>/image_N.tif``.

    ``<entity>`` is the patient's molecularly defined genetic entity (or
    ``control``). It is stored as ``genetic_entity_label`` with
    ``annotation_confidence="patient_level_entity_not_cell_level"``: it is
    **not** a statement that each cell carries the abnormality, and
    ``blast_label`` stays ``None``.

    Download-tool leftovers (``*.partial``, ``*.aspera-ckpt``) mean the
    transfer was interrupted; :meth:`validate` reports them as a blocking
    error because the dataset is then incomplete.
    """

    dataset_name = "mll_helmholtz"
    primary_label_field = "genetic_entity_label"

    def _data_root(self) -> Path:
        return self.data_dir / "data"

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors("data")
        if errors:
            return errors
        partial = self._incomplete_download_files()
        if partial:
            errors.append(
                f"Incomplete download: {len(partial)} *.partial/*.aspera-ckpt files present "
                f"(first: {partial[0].relative_to(self.data_dir).as_posix()}). "
                "Re-download before use."
            )
        return errors

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        root = self._data_root()
        for img in _rglob_images(root):
            rel = img.relative_to(root).parts
            if len(rel) != 3:
                self._reject(img, "expected data/<entity>/<patient>/<image>")
                continue
            entity, patient, _ = rel
            records.append(self._base_record(
                img, f"{patient}_{img.stem}",
                patient_id=self._ns(patient),
                subject_id=self._ns(patient),
                genetic_entity_label=entity,
                is_cropped_cell=True,
                annotation_confidence="patient_level_entity_not_cell_level",
            ))
        return records


# ─── Zenodo cell-type collection (source record to be confirmed) ────────────

class ZenodoCellTypesAdapter(DatasetAdapter):
    """Zenodo cell-type image collection. Layout:
    ``<class>/<class>/<name>.TIF`` (each class zipped separately, with
    ``__MACOSX`` folders that are ignored).

    The originating Zenodo record (DOI, version, licence) is not recorded in
    the archive and must be filled into the source metadata before use.
    No patient identifiers. A file whose inner and outer class folders
    disagree is rejected.
    """

    dataset_name = "zenodo_cell_types"

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors()
        if errors:
            return errors
        if not any(p.is_dir() and not _is_os_junk(p) for p in self.data_dir.iterdir()):
            errors.append(f"No class folders found in {self.data_dir}")
        return errors

    def load_records(self) -> List[Dict[str, Any]]:
        self.rejected = []
        records = []
        for img in _rglob_images(self.data_dir):
            rel = img.relative_to(self.data_dir).parts
            if len(rel) != 3:
                self._reject(img, "expected <class>/<class>/<image>")
                continue
            outer, inner, _ = rel
            if outer != inner:
                self._reject(img, f"class folder mismatch: {outer!r} vs {inner!r}")
                continue
            records.append(self._base_record(
                img, f"{outer}/{img.stem}",
                cell_type_label=outer,
                is_cropped_cell=True,
                annotation_confidence="dataset_folder_label",
            ))
        return records


# ─── D7 / D8: not yet implemented ────────────────────────────────────────────

class MixedLeukemiaAdapter(DatasetAdapter):
    """Mixed leukemia HPF dataset (D7). Exploratory; requires provenance and
    label audit before an adapter is written. Fails closed."""

    dataset_name = "mixed_leukemia"

    def validate(self) -> List[str]:
        errors = self._missing_dir_errors()
        errors.append("Mixed leukemia adapter not implemented - requires license and label audit")
        return errors

    def load_records(self) -> List[Dict[str, Any]]:
        raise NotImplementedError("Mixed leukemia adapter not implemented")


class GenomicsAdapter(DatasetAdapter):
    """Public genomics / biology-prior resources (D8). Not images; never paired
    with microscopy records."""

    dataset_name = "genomics"

    def validate(self) -> List[str]:
        return self._missing_dir_errors()

    def load_records(self) -> List[Dict[str, Any]]:
        return []


# ─── Adapter registry ─────────────────────────────────────────────────────────

ADAPTERS = {
    "txl_pbc": TXLPBCAdapter,
    "wbcatt": WBCAttAdapter,
    "aml_lmu": AMLLMUAdapter,
    "cnmc": CNMCAdapter,
    "allidb1": ALLIDB1Adapter,
    "allidb2": ALLIDB2Adapter,
    "mll_helmholtz": MLLHelmholtzAdapter,
    "zenodo_cell_types": ZenodoCellTypesAdapter,
    "mixed_leukemia": MixedLeukemiaAdapter,
    "genomics": GenomicsAdapter,
}


def get_adapter(dataset_name: str, data_dir: Path, metadata: Optional[SourceMetadata]) -> DatasetAdapter:
    """Get adapter for a dataset."""
    if dataset_name not in ADAPTERS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(ADAPTERS.keys())}")
    adapter_class = ADAPTERS[dataset_name]
    return adapter_class(data_dir, metadata)


def list_adapters() -> List[str]:
    """List available dataset adapters."""
    return list(ADAPTERS.keys())
