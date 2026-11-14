"""Detector-to-patch orchestration.

The previous version of this module used the pre-backend.py `MEMDetector`
API (`PatchExtractor(detector)`, `extractor.extract(...)`) that no longer
exists on the current `PatchExtractor`/`DetectorBackend` classes -- calling
`run_detection_pipeline` would have raised `AttributeError` immediately.
Nothing currently calls this function (confirmed by `grep`), so this was
dead, broken code rather than an in-use regression.

Rewritten onto the current, real APIs: `mem.detection.backend.create_detector`
(mock or real backend) and `PatchExtractor.extract_from_box`, with an explicit
`backend` parameter so callers (and tests) can select `"mock"` to guarantee no
network access or real-weights download ever occurs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from PIL import Image

from mem.detection.backend import DetectorConfig, create_detector
from mem.detection.patch_extraction import PatchConfig, PatchExtractor
from mem.data.splitting.split_lock import ManifestLeakageGuard


def run_detection_pipeline(
    manifest_path: Path,
    output_dir: Path,
    model_path: str = "yolo11n.pt",
    backend: str = "mock",
) -> List[Dict[str, Any]]:
    """Run detection and provenance-preserving patch extraction across a manifest.

    Args:
        manifest_path: Parquet manifest with one row per source image,
            carrying at minimum image_path/dataset_name/patient_id/
            subject_id/split/record_id columns.
        output_dir: Output directory (passed through for callers that save
            patches; this function does not write patches to disk itself).
        model_path: Model name/path for the detector backend.
        backend: `"mock"` (default -- no network access, no real weights)
            or `"ultralytics"` (lazily imports torch/ultralytics and may
            load real weights; callers must opt in explicitly).

    Returns:
        List of extracted patches' provenance records (as dicts).
    """
    df = pd.read_parquet(manifest_path)

    detector = create_detector(DetectorConfig(model_name=model_path), backend=backend)
    extractor = PatchExtractor(PatchConfig(output_root=str(output_dir)))

    # Guards against processing records whose claimed split membership
    # disagrees with the locked manifest's actual connected-group split.
    lock = ManifestLeakageGuard(manifest_path)

    all_patches: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        img_path = Path(row["image_path"])
        if not img_path.exists():
            continue

        image = Image.open(img_path).convert("RGB")
        detections = detector.predict(img_path)

        source_record = {
            "record_id": row.get("record_id", ""),
            "dataset_name": row.get("dataset_name", ""),
            "dataset_version": row.get("dataset_version", ""),
            "image_path": str(img_path),
            "patient_id": row.get("patient_id"),
            "subject_id": row.get("subject_id"),
            "split": row.get("split", ""),
            "split_lock_id": row.get("split_lock_id", ""),
        }

        for det in detections:
            detector_info = {
                "run_id": getattr(detector, "_model_actual_name", ""),
                "model_name": model_path,
                "checkpoint_hash": "",
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
            }
            record = extractor.extract_from_box(
                image,
                det.bbox_xyxy,
                source_record,
                patch_source="detector_prediction",
                detector_info=detector_info,
            )
            all_patches.append(record.to_dict())

    return all_patches
