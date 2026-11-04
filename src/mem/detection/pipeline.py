import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from mem.detection.yolo import MEMDetector
from mem.detection.patch_extraction import PatchExtractor
from mem.data.splitting.split_lock import SplitLock

def run_detection_pipeline(manifest_path: Path, output_dir: Path, model_path: str = "yolo11n.pt"):
    """
    Runs detection and patch extraction across the dataset.
    Ensures parent-image split guard is maintained.
    """
    df = pd.read_parquet(manifest_path)
    detector = MEMDetector(model_variant=model_path)
    extractor = PatchExtractor(detector)

    # Initialize SplitLock to ensure we don't process test images in a training loop
    # though here we process all to build the manifest.
    lock = SplitLock(manifest_path)

    all_patches = []
    for _, row in df.iterrows():
        img_path = Path(row["image_path"])
        if not img_path.exists():
            continue

        detections = detector.detect(img_path)
        patches = extractor.extract(img_path, detections)

        # Log provenance
        for p in patches:
            p["dataset_name"] = row["dataset_name"]
            p["patient_id"] = row["patient_id"]
            p["subject_id"] = row["subject_id"]
            p["split"] = row["split"]
            all_patches.append(p)

    return all_patches
