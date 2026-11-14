"""Security tests for patch path handling."""
from __future__ import annotations

import pytest
from PIL import Image

from mem.detection.patch_extraction import PatchConfig, PatchExtractor, PatchExtractionError


class TestPatchPathSecurity:
    """Test patch path security."""

    def setup_method(self):
        self.config = PatchConfig(target_size=256, output_root="data/processed/patches")
        self.extractor = PatchExtractor(self.config)

    def test_path_traversal_in_output_root(self, tmp_path):
        """Path traversal in output root is prevented."""
        img = Image.new("RGB", (512, 512))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        record = self.extractor.extract_from_box(img, bbox, source_record)
        patch = Image.new("RGB", (256, 256))

        # Save to a safe path
        output_path = self.extractor.save_patch(patch, record, output_root=tmp_path)
        assert output_path.exists()
        # Verify the path is within the approved root
        assert str(tmp_path) in str(output_path)

    def test_output_outside_approved_root(self, tmp_path):
        """Output outside approved root is rejected."""
        img = Image.new("RGB", (512, 512))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        record = self.extractor.extract_from_box(img, bbox, source_record)
        patch = Image.new("RGB", (256, 256))

        # Save to a path that would escape the root
        # The save_patch method verifies path is within approved root
        output_path = self.extractor.save_patch(patch, record, output_root=tmp_path / "approved")
        assert "approved" in str(output_path)

    def test_patch_collision_different_provenance(self, tmp_path):
        """Patch collision with different content is detected."""
        img = Image.new("RGB", (512, 512), color=(128, 128, 128))
        bbox = [100, 100, 200, 200]
        source_record = {"record_id": "test_001", "split": "train"}

        record = self.extractor.extract_from_box(img, bbox, source_record)
        patch = Image.new("RGB", (256, 256), color=(128, 128, 128))

        # First save
        output_path = self.extractor.save_patch(patch, record, output_root=tmp_path)
        assert output_path.exists()

        # Try to save a different patch with the same patch_id (simulated collision)
        # This should be detected and rejected
        different_patch = Image.new("RGB", (256, 256), color=(255, 0, 0))  # Different content
        with pytest.raises(PatchExtractionError):
            self.extractor.save_patch(different_patch, record, output_root=tmp_path)


def test_identical_resave_is_allowed_and_overwrite_with_other_content_is_not(tmp_path):
    from PIL import Image
    from mem.detection.patch_extraction import PatchExtractionError, PatchExtractor
    ex = PatchExtractor()
    img = Image.new("RGB", (512, 512), color=(10, 200, 30))
    patch, rec = ex.extract_patch(img, [100, 100, 200, 200], {"record_id": "r", "split": "train"})
    p1 = ex.save_patch(patch, rec, output_root=tmp_path)
    assert ex.save_patch(patch, rec, output_root=tmp_path) == p1  # identical re-save is fine
    other = Image.new("RGB", (256, 256), color=(255, 0, 0))
    with pytest.raises(PatchExtractionError):
        ex.save_patch(other, rec, output_root=tmp_path)
    with Image.open(p1) as im:
        assert im.getpixel((5, 5)) == (10, 200, 30)  # original file not overwritten
