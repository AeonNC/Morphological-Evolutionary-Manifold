import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from mem.preprocessing.safe_load import safe_load_image
from mem.preprocessing.qc import perform_qc, qc_passed, QCResult
from mem.preprocessing.stain import get_stain_normalizer, StainNormalizationResult
from mem.governance.fail_closed import FailClosedError

# NOTE: cv2 is NOT imported at module scope here. mem.preprocessing.stain
# already imports cv2 lazily (inside function/method bodies), so importing
# this module -- and therefore `mem.app.app`, which imports
# PreprocessingPipeline -- does not require cv2 to be installed unless a
# code path that actually needs it (macenko/reinhard transform) is invoked.


class PreprocessingPipeline:
    """
    Orchestrates safe loading, QC, and stain normalization.

    `stain_mode` selects one of the registered normalizers in
    `mem.preprocessing.stain.STAIN_NORMALIZERS` ("raw", "macenko",
    "reinhard", "augmentation_only"). For "macenko"/"reinhard", a
    `reference_image` (and, in a real run, a verified train-split
    `reference_id`) must be supplied via `fit_reference` before `process`
    is called, or the normalizer reports `success=False` with a non-fatal
    fallback-to-raw rather than crashing.
    """

    def __init__(
        self,
        config_path: str = "configs/base.yaml",
        stain_mode: str = "raw",
        reference_image_path: Optional[Path] = None,
        reference_id: str = "",
        reference_split: str = "train",
    ) -> None:
        self.config_path = config_path
        self.stain_mode = stain_mode
        self.normalizer = get_stain_normalizer(stain_mode)
        self._fitted = stain_mode in ("raw", "augmentation_only")
        if reference_image_path is not None:
            self.fit_reference(reference_image_path, reference_id=reference_id, reference_split=reference_split)

    def fit_reference(
        self,
        reference_image_path: Path,
        reference_id: str = "",
        reference_split: str = "train",
    ) -> None:
        """Fit the active stain normalizer on a single reference image.

        Delegates train-only enforcement to `StainNormalizer.fit`
        (`mem.preprocessing.fit_guard.StainReferenceGuard`), which raises
        `FitGuardError` if `reference_split != "train"`.
        """
        from PIL import Image

        ref_img = safe_load_image(Path(reference_image_path))
        if ref_img is None:
            raise FailClosedError(
                f"Failed to load stain reference image: {reference_image_path}",
                stage="preprocessing.fit_reference",
            )
        self.normalizer.fit([ref_img], reference_id=reference_id, reference_split=reference_split)
        self._fitted = True

    def run_qc(self, image_paths: List[Path]) -> List[Dict[str, Any]]:
        """Run QC over an explicit list of image paths.

        There is no implicit dataset discovery here: `config_path` is not
        read to enumerate images, and no synthetic/mocked metrics are
        returned. Callers (e.g. a dataset-manifest-driven script) must
        supply the paths to check. A failed load is recorded as a QC
        failure entry rather than raising, so one bad file does not abort
        a batch QC pass.
        """
        results: List[Dict[str, Any]] = []
        for path in image_paths:
            img_pil = safe_load_image(Path(path))
            if img_pil is None:
                results.append({"image": str(path), "error": "Load failed", "passed": False})
                continue
            qc = perform_qc(np.array(img_pil))
            results.append({
                "image": str(path),
                "blur": qc.blur_score,
                "brightness": qc.brightness_score,
                "passed": qc_passed(qc),
                "flags": list(qc.flags),
            })
        return results

    def process(
        self, image_path: Path
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Processes a single image: Load -> QC -> Normalize.

        Returns (None, {"error": ...}) on a hard failure (unreadable file,
        unknown stain mode). On success returns (array, qc_metadata) where
        qc_metadata always carries both the QCResult and the
        StainNormalizationResult so callers can see degraded/fallback
        state rather than having it silently swallowed.
        """
        # 1. Safe Load
        img_pil = safe_load_image(image_path)
        if img_pil is None:
            return None, {"error": "Load failed"}

        # 2. QC (on the image as loaded, before any stain transform)
        qc_result = perform_qc(np.array(img_pil))

        # 3. Stain Normalization (lazily imports cv2 inside stain.py only
        # for macenko/reinhard; raw/augmentation_only never touch cv2)
        normalized_img, stain_result = self.normalizer.transform(img_pil)

        metadata: Dict[str, Any] = {
            "qc": qc_result,
            "stain": stain_result,
            "status": "pass" if qc_passed(qc_result) else "fail",
            "reason": ";".join(qc_result.flags) if qc_result.flags else "",
        }
        return np.array(normalized_img), metadata
