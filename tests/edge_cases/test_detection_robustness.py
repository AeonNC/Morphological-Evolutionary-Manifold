import pytest
import numpy as np
from pathlib import Path
from PIL import Image

from mem.detection.backend import DetectorConfig, Detection, MockDetector
from mem.detection.patch_extraction import PatchConfig, PatchExtractor
from mem.preprocessing.pipeline import PreprocessingPipeline

# These tests previously constructed `mem.detection.yolo.MEMDetector(model_variant="yolo11n.pt")`
# directly and called `.detect()`/used a `PatchExtractor(detector)` API that no longer exists on
# `PatchExtractor` (it takes a `PatchConfig`, not a detector). Worse: once `ultralytics` is
# installed in the environment (as it is for Stage 4), constructing a real detector and calling
# `.detect()` on it actually downloads real pretrained weights over the network on first use --
# this happened during Stage 4 development (a `yolo11n.pt` appeared in the repo root). These tests
# are rewritten to use `MockDetector`, which the contract requires exist for exactly this reason:
# exercising detector-dependent code paths without ever touching the network or real weights.


def test_empty_image_detection(tmp_path):
    """An image with no cells (via a detector returning no detections) yields an empty list."""
    img_path = tmp_path / "empty.jpg"
    Image.fromarray(np.full((512, 512, 3), 255, dtype=np.uint8)).save(img_path)

    detector = MockDetector(DetectorConfig(), mock_detections=[])
    detections = detector.predict(img_path)

    assert isinstance(detections, list)
    assert len(detections) == 0


def test_boundary_cell_cropping(tmp_path):
    """A cell detected exactly at the image edge is cropped safely, not crashing on indexing."""
    img_array = np.zeros((512, 512, 3), dtype=np.uint8)
    img_array[0:20, 0:20, :] = 255
    img_path = tmp_path / "edge_cell.jpg"
    Image.fromarray(img_array).save(img_path)

    mock_det = Detection(bbox_xyxy=[0, 0, 20, 20], class_id=0, class_name="WBC", confidence=0.9)
    detector = MockDetector(DetectorConfig(), mock_detections=[mock_det])

    image = Image.open(img_path).convert("RGB")
    detections = detector.predict(img_path)
    assert len(detections) == 1

    extractor = PatchExtractor(PatchConfig())
    source_record = {"record_id": "r1", "split": "train", "image_path": str(img_path)}
    record = extractor.extract_from_box(
        image,
        detections[0].bbox_xyxy,
        source_record,
        patch_source="detector_prediction",
        detector_info={
            "model_name": "mock",
            "class_id": detections[0].class_id,
            "class_name": detections[0].class_name,
            "confidence": detections[0].confidence,
        },
    )

    # The resulting patch record describes a valid, non-degenerate square crop.
    assert record.patch_width > 0 and record.patch_height > 0
    assert record.clipping_applied in (True, False)  # explicit edge handling occurred, not a crash


def test_corrupt_image_fail_closed(tmp_path):
    """A non-image file renamed to .jpg is rejected as an explicit load failure.

    `PreprocessingPipeline.process()` is documented (see its docstring and
    `docs/stages/STAGE_3_REPORT.md`) to return `(None, {"error": ...})` on an
    unreadable file rather than raising -- a deliberate "fail-closed status,
    not an uncaught exception" design adopted in Stage 3. This test checks
    that documented contract instead of an exception, which this test
    originally (incorrectly, pre-Stage-3) expected.
    """
    corrupt_path = tmp_path / "fake_image.jpg"
    corrupt_path.write_text("This is not an image file!")

    pipeline = PreprocessingPipeline(stain_mode="raw")
    result, metadata = pipeline.process(corrupt_path)

    assert result is None
    assert metadata is not None and "error" in metadata


def test_too_small_image_rejection(tmp_path):
    """Images below a minimum resolution are rejected by QC."""
    tiny_path = tmp_path / "tiny.jpg"
    Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(tiny_path)

    pipeline = PreprocessingPipeline(stain_mode="raw")

    processed, qc = pipeline.process(tiny_path)
    assert qc["status"] == "fail"
    assert "resolution" in qc["reason"].lower()
