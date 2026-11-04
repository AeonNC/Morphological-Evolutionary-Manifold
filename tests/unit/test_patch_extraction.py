"""Unit tests for patch extraction."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from mem.detection.patch_extraction import (
    PatchConfig,
    PatchExtractor,
    PatchExtractionError,
    PatchRecord,
)


class TestPatchConfig:
    """Test patch configuration validation."""

    def test_default_config_valid(self):
        """Default config should be valid."""
        config = PatchConfig()
        config.validate()  # Should not raise

    def test_invalid_target_size(self):
        """Invalid target size should raise."""
        config = PatchConfig(target_size=16)
        with pytest.raises(ValueError):
            config.validate()

    def test_invalid_padding_ratio(self):
        """Invalid padding ratio should raise."""
        config = PatchConfig(context_padding_ratio=1.5)
        with pytest.raises(ValueError):
            config.validate()

    def test_invalid_edge_mode(self):
        """Invalid edge mode should raise."""
        config = PatchConfig(edge_padding_mode="invalid")
        with pytest.raises(ValueError):
            config.validate()


class TestPatchExtraction:
    """Test patch extraction functionality."""

    def setup_method(self):
        self.config = PatchConfig(
            target_size=256,
            context_padding_ratio=0.15,
            edge_padding_mode="reflect",
        )
        self.extractor = PatchExtractor(self.config)

    def test_valid_box_extraction(self):
        """Extract patch from valid box."""
        img = Image.new("RGB", (512, 512), color=(128, 128, 128))
        bbox = [100, 100, 200, 200]
        source_record = {
            "record_id": "test_001",
            "dataset_name": "txl_pbc",
            "split": "train",
            "parent_image_id": "img_001",
        }

        record = self.extractor.extract_from_box(img, bbox, source_record)

        assert record.patch_id.startswith("patch_")
        assert record.split == "train"
        assert record.parent_image_id == "img_001"
        assert record.patch_source == "ground_truth"
        assert record.target_patch_size == 256

    def test_input_not_modified(self):
        """Input image should not be modified."""
        img = Image.new("RGB", (512, 512), color=(128, 128, 128))
        original = np.array(img).copy()
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        self.extractor.extract_from_box(img, bbox, source_record)

        assert np.array_equal(np.array(img), original)

    def test_invalid_box_reversed_coords(self):
        """Reversed coordinates should be rejected."""
        img = Image.new("RGB", (512, 512))
        bbox = [200, 100, 100, 200]  # x1 > x2
        source_record = {"record_id": "test_001", "split": "train"}

        with pytest.raises(PatchExtractionError):
            self.extractor.extract_from_box(img, bbox, source_record)

    def test_invalid_box_zero_area(self):
        """Zero-area box should be rejected."""
        img = Image.new("RGB", (512, 512))
        bbox = [100, 100, 100, 200]  # x1 == x2
        source_record = {"record_id": "test_001", "split": "train"}

        with pytest.raises(PatchExtractionError):
            self.extractor.extract_from_box(img, bbox, source_record)

    def test_invalid_box_nan(self):
        """NaN coordinates should be rejected."""
        img = Image.new("RGB", (512, 512))
        bbox = [float("nan"), 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        with pytest.raises(PatchExtractionError):
            self.extractor.extract_from_box(img, bbox, source_record)

    def test_invalid_box_fully_outside(self):
        """Fully outside box should be rejected."""
        img = Image.new("RGB", (512, 512))
        bbox = [600, 600, 700, 700]  # Outside 512x512 image
        source_record = {"record_id": "test_001", "split": "train"}

        with pytest.raises(PatchExtractionError):
            self.extractor.extract_from_box(img, bbox, source_record)

    def test_edge_box_with_reflection(self):
        """Box at image edge should use reflected padding."""
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        bbox = [0, 0, 50, 50]  # Top-left corner
        source_record = {"record_id": "test_001", "split": "train"}

        record = self.extractor.extract_from_box(img, bbox, source_record)

        assert record.reflection_padding_applied or record.clipping_applied

    def test_output_shape(self):
        """Output patch should be target_size x target_size."""
        img = Image.new("RGB", (512, 512), color=(128, 128, 128))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        record = self.extractor.extract_from_box(img, bbox, source_record)

        assert record.patch_width == 256
        assert record.patch_height == 256

    def test_split_inheritance(self):
        """Patch should inherit parent split."""
        img = Image.new("RGB", (512, 512))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "val"}

        record = self.extractor.extract_from_box(img, bbox, source_record)

        assert record.split == "val"

    def test_no_split_rejected(self):
        """Missing split should be rejected."""
        img = Image.new("RGB", (512, 512))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001"}  # No split

        with pytest.raises(PatchExtractionError):
            self.extractor.extract_from_box(img, bbox, source_record)

    def test_detector_prediction_mode(self):
        """Detector prediction mode should store detector info."""
        img = Image.new("RGB", (512, 512))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}
        detector_info = {
            "run_id": "run_001",
            "model_name": "yolo11n.pt",
            "checkpoint_hash": "abc123",
            "class_id": 0,
            "class_name": "WBC",
            "confidence": 0.95,
        }

        record = self.extractor.extract_from_box(
            img, bbox, source_record, patch_source="detector_prediction", detector_info=detector_info
        )

        assert record.patch_source == "detector_prediction"
        assert record.detector_run_id == "run_001"
        assert record.detector_model_name == "yolo11n.pt"
        assert record.detector_confidence == 0.95

    def test_save_patch(self, tmp_path):
        """Save patch to disk."""
        img = Image.new("RGB", (512, 512), color=(128, 128, 128))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        record = self.extractor.extract_from_box(img, bbox, source_record)
        patch = Image.new("RGB", (256, 256), color=(128, 128, 128))

        output_path = self.extractor.save_patch(patch, record, output_root=tmp_path)

        assert output_path.exists()
        assert "train" in str(output_path)
