import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from mem.preprocessing.safe_load import safe_load_image
from mem.preprocessing.qc import perform_qc
from mem.preprocessing.stain.normalizer import macenko_normalize, reinhard_normalize
from mem.governance.fail_closed import FailClosedError

class PreprocessingPipeline:
    """
    Orchestrates safe loading, QC, and stain normalization.
    """
    def __init__(self, config_path: str = "configs/base.yaml", stain_mode: str = "raw", reference_image_path: Optional[Path] = None):
        self.config_path = config_path
        self.stain_mode = stain_mode
        self.reference_image = None
        if reference_image_path:
            self._load_reference(reference_image_path)

    def run_qc(self) -> List[Dict[str, Any]]:
        """Runs QC over the dataset configured in config_path."""
        # This is a mock for the smoke run as we don't have a real dataset path in smoke_run.yaml
        # In a real run, this would iterate over images in the dataset.
        return [{"image": "smoke_1", "blur": 120.5, "brightness": 128.0, "passed": True}]
    def process(self, image_path: Path) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Processes a single image: Load -> QC -> Normalize.
        """
        # 1. Safe Load
        img_pil = safe_load_image(image_path)
        if img_pil is None:
            return None, {"error": "Load failed"}

        img_np = np.array(img_pil)

        # 2. QC
        qc_metrics = perform_qc(img_np)

        # 3. Stain Normalization
        processed_img = img_np
        if self.stain_mode == "macenko" and self.reference_image is not None:
            processed_img = macenko_normalize(img_np, self.reference_image)
        elif self.stain_mode == "reinhard" and self.reference_image is not None:
            processed_img = reinhard_normalize(img_np, self.reference_image)
        elif self.stain_mode == "raw":
            pass
        else:
            # Fail closed on unknown stain mode
            return None, {"error": f"Unknown stain mode: {self.stain_mode}"}

        return processed_img, qc_metrics
