"""Stage 3 contract tests: preprocessing determinism, replay, and failure provenance.

These are synthetic-fixture tests only (PIL.Image.new / numpy arrays), per
the Shared Project Contract's prohibition on downloading real datasets.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from mem.preprocessing.augmentation import Augmenter, AugmentationConfig
from mem.preprocessing.fit_guard import FitGuardError
from mem.preprocessing.qc import ImageQC, perform_qc, qc_passed
from mem.preprocessing.stain import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    RawNormalizer,
    get_stain_normalizer,
)


def _rgb_image(color=(180, 90, 60), size=(64, 64)) -> Image.Image:
    return Image.new("RGB", size, color=color)


# --- Augmentation: same input/config/seed -> same output -------------------


class TestAugmentationDeterminism:
    def test_same_seed_config_record_view_reproduces_output(self):
        config = AugmentationConfig(rotation_range=10, noise_probability=0.5)
        a1 = Augmenter(config, seed=7)
        a2 = Augmenter(config, seed=7)
        img = _rgb_image()

        out1, meta1 = a1.augment_view(img, record_id="rec_001", view_id=0, epoch=0, run_seed=7)
        out2, meta2 = a2.augment_view(img, record_id="rec_001", view_id=0, epoch=0, run_seed=7)

        assert meta1.seed == meta2.seed
        assert np.array_equal(np.array(out1), np.array(out2))
        assert meta1.parameters == meta2.parameters

    def test_replay_independent_of_prior_calls(self):
        """A fresh Augmenter and one that already ran several `__call__`s
        must produce the identical `augment_view` result for the same
        (run_seed, epoch, record_id, view_id) -- augment_view must not
        depend on how many prior calls mutated the running RNG."""
        config = AugmentationConfig(rotation_range=10, noise_probability=0.5)
        fresh = Augmenter(config, seed=7)
        used = Augmenter(config, seed=7)
        img = _rgb_image()
        for _ in range(5):
            used(img)  # mutate `used`'s running RNG state

        out_fresh, meta_fresh = fresh.augment_view(img, record_id="rec_001", view_id=2, run_seed=7)
        out_used, meta_used = used.augment_view(img, record_id="rec_001", view_id=2, run_seed=7)

        assert np.array_equal(np.array(out_fresh), np.array(out_used))
        assert meta_fresh.parameters == meta_used.parameters

    def test_different_view_ids_produce_valid_different_views(self):
        config = AugmentationConfig(rotation_range=10, noise_probability=0.5)
        augmenter = Augmenter(config, seed=7)
        img = _rgb_image()

        out_v0, meta_v0 = augmenter.augment_view(img, record_id="rec_001", view_id=0, run_seed=7)
        out_v1, meta_v1 = augmenter.augment_view(img, record_id="rec_001", view_id=1, run_seed=7)

        assert meta_v0.seed != meta_v1.seed
        assert not np.array_equal(np.asarray(out_v0.resize((8, 8))), np.asarray(out_v1.resize((8, 8))))
        # Both views are still valid RGB images (random_crop legitimately
        # changes size, so dimensions are not expected to match `img`).
        assert out_v0.mode == "RGB" == out_v1.mode
        assert out_v0.size[0] > 0 and out_v0.size[1] > 0
        assert out_v1.size[0] > 0 and out_v1.size[1] > 0

    def test_input_array_not_mutated(self):
        config = AugmentationConfig(rotation_range=10, noise_probability=1.0)
        augmenter = Augmenter(config, seed=7)
        img = _rgb_image()
        original = np.array(img).copy()

        augmenter.augment_view(img, record_id="rec_001", view_id=0, run_seed=7)

        assert np.array_equal(np.array(img), original)

    def test_derive_seed_varies_with_view_id(self):
        s0 = Augmenter.derive_seed(run_seed=1, epoch=0, worker_id=0, sample_id="x", config_version="1.0.0", view_id=0)
        s1 = Augmenter.derive_seed(run_seed=1, epoch=0, worker_id=0, sample_id="x", config_version="1.0.0", view_id=1)
        assert s0 != s1

    def test_derive_seed_default_view_id_backward_compatible(self):
        """Omitting view_id must reproduce the pre-Stage-3 seed contract
        (view_id defaults to 0), so existing callers are unaffected."""
        s_explicit = Augmenter.derive_seed(run_seed=1, epoch=2, worker_id=0, sample_id="x", config_version="1.0.0", view_id=0)
        s_default = Augmenter.derive_seed(run_seed=1, epoch=2, worker_id=0, sample_id="x", config_version="1.0.0")
        assert s_explicit == s_default

    def test_metadata_records_real_hashes(self):
        config = AugmentationConfig(rotation_range=0, noise_probability=0)
        augmenter = Augmenter(config, seed=7)
        img = _rgb_image()
        out, meta = augmenter.augment_view(img, record_id="rec_001", view_id=0, run_seed=7)
        assert meta.input_hash != ""
        assert meta.output_hash != ""
        # get_metadata should match augment_view's own hashing scheme.
        recomputed = augmenter.get_metadata(img, out)
        assert recomputed.input_hash == meta.input_hash
        assert recomputed.output_hash == meta.output_hash


# --- Stain normalization: reference-selection membership --------------------


class TestStainReferenceMembership:
    def test_macenko_rejects_non_train_reference(self):
        normalizer = MacenkoNormalizer()
        ref = [_rgb_image()]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref, reference_id="ref_1", reference_split="val")

    def test_reinhard_rejects_non_train_reference(self):
        normalizer = ReinhardNormalizer()
        ref = [_rgb_image()]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref, reference_id="ref_1", reference_split="test")

    def test_macenko_rejects_reference_outside_known_train_ids(self):
        """A bare 'train' string is insufficient: the reference_id must
        also be a member of the locked train-record set when one is
        supplied to the guard."""
        normalizer = MacenkoNormalizer()
        normalizer.reference_guard.strict = True
        normalizer.reference_guard.train_record_ids = {"ref_known"}
        ref = [_rgb_image()]
        with pytest.raises(FitGuardError):
            normalizer.fit(ref, reference_id="ref_unknown", reference_split="train")


# --- Normalization: extreme settings / malformed / constant / tiny input ---


class TestNormalizationRobustness:
    def test_raw_handles_constant_image(self):
        normalizer = RawNormalizer()
        img = Image.new("RGB", (32, 32), color=(0, 0, 0))
        out, result = normalizer.transform(img)
        assert result.success
        assert np.array(out).std() == 0

    def test_raw_handles_tiny_image(self):
        normalizer = RawNormalizer()
        img = Image.new("RGB", (2, 2), color=(10, 20, 30))
        out, result = normalizer.transform(img)
        assert result.success
        assert out.size == (2, 2)

    def test_macenko_transform_before_fit_fails_closed_not_crash(self):
        normalizer = MacenkoNormalizer()
        img = _rgb_image()
        out, result = normalizer.transform(img)
        assert result.success is False
        assert result.fallback_used is True
        # Fails closed to the original image, never raises.
        assert np.array_equal(np.array(out), np.array(img))

    def test_unknown_stain_method_rejected(self):
        with pytest.raises(ValueError):
            get_stain_normalizer("not_a_real_method")

    def test_macenko_failure_provenance_survives_exception_in_transform(self):
        """If the fitted normalizer's internal math raises, `transform`
        must still return a populated, explanatory StainNormalizationResult
        (fallback_used=True, reason set) rather than letting the exception
        propagate and losing all provenance."""
        normalizer = MacenkoNormalizer()
        ref = [_rgb_image(), _rgb_image(color=(170, 80, 50))]
        normalizer.fit(ref, reference_id="ref_1", reference_split="train")
        # Corrupt the fitted state to force an internal exception on transform.
        normalizer.max_concentrations = None

        img = _rgb_image()
        out, result = normalizer.transform(img)

        assert result.success is False
        assert result.fallback_used is True
        assert result.fallback_reason != ""
        assert np.array_equal(np.array(out), np.array(img))


# --- QC: pixel range / channel correctness / size -----------------------


class TestQCPixelAndSize:
    def test_qc_flags_too_small_image(self):
        arr = np.zeros((10, 10, 3), dtype=np.uint8)
        result = perform_qc(arr)
        assert "TOO_SMALL_RESOLUTION" in result.flags
        assert qc_passed(result) is False

    def test_qc_reports_width_height_within_range(self):
        arr = (np.random.default_rng(0).integers(0, 255, size=(64, 48, 3))).astype(np.uint8)
        result = perform_qc(arr)
        assert result.width == 48 and result.height == 64
        assert 0 <= result.brightness_score <= 255

    def test_qc_handles_grayscale_array(self):
        arr = np.full((40, 40), 128, dtype=np.uint8)
        result = ImageQC().compute_all(Image.fromarray(arr))
        assert result.width == 40 and result.height == 40
