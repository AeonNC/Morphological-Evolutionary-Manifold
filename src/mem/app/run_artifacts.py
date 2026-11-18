"""Saved run artifacts for one interface analysis (output contract §4; Research Use Only).

One analysis of one field image becomes a self-describing bundle:

    config.json            app configuration and review policy actually used
    environment.json       Python, platform and package versions (read from metadata, no imports)
    report.json            per-cell suggestions, review queue, model provenance
    case_analysis.json     case-level findings, diversity, rare-cell, biology context
    embeddings.npy         one embedding per detected cell, float32, row order = embedding_index.csv
    embedding_index.csv    row -> cell_index, label, probability, review status, box
    explanations.json      per-cell explanations (optional)
    reviewer.json          reviewer decisions (optional; only after every cell is decided)
    inventory.json         SHA-256 and size of every file above + a bundle hash over the whole inventory

`verify_bundle` recomputes everything and fails closed: missing, extra or altered files, an
embedding row count that does not match the cells, or a broken row->cell map all raise.

The source image is NOT stored, only its SHA-256 (from the report): bundles can be shared for
reproducibility without moving smear images. Pure NumPy/stdlib, unit-tested.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import sys
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

BUNDLE_VERSION = 1
REQUIRED = ("config.json", "environment.json", "report.json", "case_analysis.json",
            "embeddings.npy", "embedding_index.csv")
OPTIONAL = ("explanations.json", "reviewer.json")
INVENTORY = "inventory.json"
PACKAGES = ("numpy", "torch", "torchvision", "timm", "ultralytics", "pillow", "streamlit", "gudhi", "scikit-learn")
INDEX_FIELDS = ("row", "cell_index", "label", "prob", "needs_review", "x1", "y1", "x2", "y2")


class RunBundleError(RuntimeError):
    """A run bundle is incomplete, inconsistent or altered."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _json(obj: Any) -> bytes:
    return json.dumps(obj, indent=1, sort_keys=True, default=str).encode()


def environment_fingerprint() -> Dict[str, Any]:
    """Versions from installed-package metadata (does not import torch etc.); absent -> None."""
    pk: Dict[str, Optional[str]] = {}
    for p in PACKAGES:
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pk[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "packages": pk}


def _index_csv(cells) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=INDEX_FIELDS, lineterminator="\n")
    w.writeheader()
    for row, c in enumerate(cells):
        x1, y1, x2, y2 = c["bbox_xyxy"]
        w.writerow({"row": row, "cell_index": c["cell_index"], "label": c["label"], "prob": f"{c['prob']:.6f}",
                    "needs_review": int(bool(c["needs_review"])), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return buf.getvalue().encode()


def build_bundle(*, report: Mapping[str, Any], case: Mapping[str, Any], embeddings: Optional[np.ndarray],
                 config: Mapping[str, Any], explanations: Optional[Any] = None,
                 reviewer: Optional[Mapping[str, Any]] = None) -> Dict[str, bytes]:
    """All bundle files as {name: bytes}, inventory last. Raises if embeddings and cells disagree."""
    cells = list(report["cells"])
    emb = np.zeros((0, 0), np.float32) if embeddings is None else np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(cells):
        raise RunBundleError(f"embeddings shape {emb.shape} does not match {len(cells)} cells")
    if not np.isfinite(emb).all():
        raise RunBundleError("embeddings contain non-finite values")
    buf = io.BytesIO()
    np.save(buf, emb, allow_pickle=False)
    files: Dict[str, bytes] = {
        "config.json": _json(dict(config)),
        "environment.json": _json(environment_fingerprint()),
        "report.json": _json(dict(report)),
        "case_analysis.json": _json(dict(case)),
        "embeddings.npy": buf.getvalue(),
        "embedding_index.csv": _index_csv(cells),
    }
    if explanations is not None:
        files["explanations.json"] = _json(explanations)
    if reviewer is not None:
        files["reviewer.json"] = _json(dict(reviewer))
    entries = {n: {"sha256": _sha(b), "bytes": len(b)} for n, b in sorted(files.items())}
    inv = {
        "bundle_version": BUNDLE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_sha256": report.get("image_sha256"),
        "classifier_checkpoint_sha256": (report.get("provenance") or {}).get("classifier_checkpoint_sha256"),
        "config_sha256": entries["config.json"]["sha256"],
        "n_cells": len(cells),
        "embedding_dim": int(emb.shape[1]),
        "files": entries,
        "note": "Research Use Only. Source image not included; identified by image_sha256.",
    }
    inv["bundle_sha256"] = _sha(_json(inv))  # covers every inventory field, not only the file list
    files[INVENTORY] = _json(inv)
    return files


def write_bundle(files: Mapping[str, bytes], out_dir: Union[str, Path]) -> Path:
    """Write to a new directory (refuses to overwrite an existing bundle)."""
    out = Path(out_dir)
    if (out / INVENTORY).exists():
        raise RunBundleError(f"bundle already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    for n, b in files.items():
        (out / n).write_bytes(b)
    return out


def zip_bundle(files: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(files):
            z.writestr(n, files[n])
    return buf.getvalue()


def _read(src: Union[str, Path, bytes]) -> Dict[str, bytes]:
    if isinstance(src, (bytes, bytearray)):
        with zipfile.ZipFile(io.BytesIO(src)) as z:
            return {n: z.read(n) for n in z.namelist()}
    p = Path(src)
    if p.is_file():
        with zipfile.ZipFile(p) as z:
            return {n: z.read(n) for n in z.namelist()}
    return {f.name: f.read_bytes() for f in p.iterdir() if f.is_file()}


def verify_bundle(src: Union[str, Path, bytes]) -> Dict[str, Any]:
    """Integrity check (fail closed). Returns a short summary on success."""
    files = _read(src)
    if INVENTORY not in files:
        raise RunBundleError("inventory.json missing")
    inv = json.loads(files[INVENTORY])
    if inv.get("bundle_version") != BUNDLE_VERSION:
        raise RunBundleError(f"unsupported bundle version {inv.get('bundle_version')!r}")
    listed = inv["files"]
    missing = [n for n in REQUIRED if n not in listed]
    if missing:
        raise RunBundleError(f"required files not in inventory: {missing}")
    present = set(files) - {INVENTORY}
    if present != set(listed):
        raise RunBundleError(f"files differ from inventory: extra {sorted(present - set(listed))}, "
                             f"missing {sorted(set(listed) - present)}")
    for n, e in listed.items():
        if _sha(files[n]) != e["sha256"] or len(files[n]) != e["bytes"]:
            raise RunBundleError(f"{n} altered (hash or size mismatch)")
    body = {k: v for k, v in inv.items() if k != "bundle_sha256"}
    if _sha(_json(body)) != inv.get("bundle_sha256"):
        raise RunBundleError("inventory altered (bundle hash mismatch)")
    report = json.loads(files["report.json"])
    emb = np.load(io.BytesIO(files["embeddings.npy"]), allow_pickle=False)
    idx = list(csv.DictReader(io.StringIO(files["embedding_index.csv"].decode())))
    n = len(report["cells"])
    if emb.shape[0] != n or len(idx) != n or inv["n_cells"] != n:
        raise RunBundleError(f"cell count mismatch: report {n}, embeddings {emb.shape[0]}, index {len(idx)}, "
                             f"inventory {inv['n_cells']}")
    for row, (r, c) in enumerate(zip(idx, report["cells"])):
        if int(r["row"]) != row or int(r["cell_index"]) != c["cell_index"] or r["label"] != c["label"]:
            raise RunBundleError(f"embedding_index row {row} does not match report cell {c['cell_index']}")
    if inv.get("image_sha256") != report.get("image_sha256"):
        raise RunBundleError("image hash differs between inventory and report")
    return {"ok": True, "n_cells": n, "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
            "bundle_sha256": inv["bundle_sha256"], "image_sha256": inv["image_sha256"]}
