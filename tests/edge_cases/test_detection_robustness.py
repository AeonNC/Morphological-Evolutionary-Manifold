import pytest
import numpy as np
from pathlib import Path
from PIL import Image
from mem.detection.yolo import MEMDetector
from mem.detection.patch_extraction import PatchExtractor
from mem.preprocessing.pipeline import PreprocessingPipeline

def test_empty_image_detection(tmp_path):
    """Test that an image with no cells returns an empty detection list without crashing."""
    # Create a blank white image (no cells)
    img_path = tmp_path / "empty.jpg"
    Image.fromarray(np.full((512, 512, 3), 255, dtype=np.uint8)).save(img_path)

    detector = MEMDetector(model_variant="yolo11n.pt")
    detections = detector.detect(img_path)

    assert isinstance(detections, list)
    assert len(detections) == 0

def test_boundary_cell_cropping(tmp_path):
    """Test that cells on the very edge of the image are cropped safely."""
    # Create a black image with a white square at the very edge (0,0)
    img_array = np.zeros((512, 512, 3), dtype=np.uint8)
    img_array[0:20, 0:20, :] = 255
    img_path = tmp_path / "edge_cell.jpg"
    Image.fromarray(img_array).save(img_path)

    # Mock detection: cell exactly at (0,0) with size 20x20
    mock_detections = [{"bbox": [0, 0, 20, 20], "conf": 0.9, "class": 0}]

    detector = MEMDetector(model_variant="yolo11n.pt")
    extractor = PatchExtractor(detector)

    patches = extractor.extract(img_path, mock_detections)

    assert len(patches) == 1
    # The resulting patch should be a valid image, not crash due to indexing
    assert patches[0].shape[0] > 0 and patches[0].shape[1] > 0

def test_corrupt_image_fail_closed(tmp_path):
    """Test that a non-image file renamed to .jpg triggers a Fail-Closed stop."""
    # Create a text file but name it .jpg
    corrupt_path = tmp_path / "fake_image.jpg"
    corrupt_path.write_text("This is not an image file!")

    pipeline = PreprocessingPipeline(stain_mode="raw")

    # Preprocessing should catch the error during safe_load
    with pytest.raises(Exception):
        pipeline.process(corrupt_path)

def test_too_small_image_rejection(tmp_path):
    """Test that images below a minimum resolution are rejected by QC."""
    # Create a tiny 10x10 image
    tiny_path = tmp_path / "tiny.jpg"
    Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(tiny_path)

    pipeline = PreprocessingPipeline(stain_mode="raw")

    # We expect the QC check to fail for an image this small
    processed, qc = pipeline.process(tiny_path)
    assert qc["status"] == "fail"
    assert "resolution" in qc["reason"].lower()
