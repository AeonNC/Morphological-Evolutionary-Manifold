"""Deterministic augmentation pipeline for blood smear images.

Uses a single numpy.random.Generator for all stochastic operations.
No global RNG state is used. All parameters are explicitly sampled.

Reproducibility contract:
    output_a = augmenter(image, seed=42)
    output_b = augmenter(image, seed=42)
    => output_a and output_b are array-identical

    augmenter_a = Augmenter(config, seed=42)
    augmenter_b = Augmenter(config, seed=42)
    outputs_a = [augmenter_a(img) for img in images]
    outputs_b = [augmenter_b(img) for img in images]
    => corresponding outputs are identical (sequence reproducibility)

    Training: seed derivation = hash(run_seed, epoch, worker_id, sample_id) % 2^32
    => stochastic across epochs/calls, reproducible across runs
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass
class AugmentationConfig:
    """Configuration for augmentation pipeline.

    All parameters are conservative and designed for blood smear images.
    No augmentation changes clinical label semantics.
    """
    # Geometric
    random_crop: bool = True
    crop_scale: Tuple[float, float] = (0.8, 1.0)
    rotation_range: float = 15.0  # degrees
    horizontal_flip: bool = True
    vertical_flip: bool = False  # PROHIBITED unless justified

    # Color
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    saturation_range: Tuple[float, float] = (0.8, 1.2)

    # Quality
    blur_probability: float = 0.1
    blur_radius: Tuple[float, float] = (0.5, 1.5)
    noise_probability: float = 0.1
    noise_std: Tuple[float, float] = (1.0, 5.0)
    compression_probability: float = 0.1
    compression_quality: Tuple[int, int] = (50, 95)

    # Stain perturbation (conservative)
    stain_perturbation: bool = True
    stain_brightness_range: Tuple[float, float] = (0.9, 1.1)
    stain_contrast_range: Tuple[float, float] = (0.9, 1.1)

    # Version for reproducibility tracking
    version: str = "1.0.0"

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.rotation_range < 0 or self.rotation_range > 45:
            raise ValueError(f"rotation_range must be in [0, 45], got {self.rotation_range}")
        if not (0 < self.crop_scale[0] <= self.crop_scale[1] <= 1.0):
            raise ValueError(f"crop_scale must satisfy 0 < min <= max <= 1.0, got {self.crop_scale}")
        if self.blur_probability < 0 or self.blur_probability > 1:
            raise ValueError(f"blur_probability must be in [0, 1], got {self.blur_probability}")
        if self.noise_probability < 0 or self.noise_probability > 1:
            raise ValueError(f"noise_probability must be in [0, 1], got {self.noise_probability}")
        if self.compression_probability < 0 or self.compression_probability > 1:
            raise ValueError(f"compression_probability must be in [0, 1], got {self.compression_probability}")
        if self.vertical_flip:
            raise ValueError("vertical_flip is prohibited unless explicitly justified for blood smear images")


@dataclass
class AugmentationMetadata:
    """Metadata for a single augmentation call."""
    seed: int
    config_version: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    input_hash: str = ""
    output_hash: str = ""
    timestamp: str = ""


class Augmenter:
    """Deterministic augmentation pipeline.

    Uses a single numpy.random.Generator for all stochastic operations.
    No global RNG state is used.

    Seed derivation for training:
        sample_seed = int(hashlib.sha256(
            f"{run_seed}:{epoch}:{worker_id}:{sample_id}:{config.version}".encode()
        ).hexdigest()[:8], 16)
    """

    def __init__(self, config: Optional[AugmentationConfig] = None, seed: int = 42) -> None:
        self.config = config or AugmentationConfig()
        self.config.validate()
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._call_count = 0

    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply augmentation pipeline to an image.

        Args:
            img: PIL Image to augment.

        Returns:
            Augmented PIL Image (new object, input not modified).
        """
        result, _params = self._apply_all(img)
        return result

    def get_metadata(self, img: Image.Image, output: Image.Image) -> AugmentationMetadata:
        """Get metadata for an augmentation input/output pair.

        Computes real input/output hashes so that two different calls are
        provably distinguishable; does not fabricate a `parameters` dict
        (the per-call parameter set is only available from `augment_view`,
        which records it directly -- `__call__`'s parameters are
        intentionally ephemeral since it mutates a running RNG sequence
        rather than deriving a replayable per-sample seed).
        """
        return AugmentationMetadata(
            seed=self.seed,
            config_version=self.config.version,
            parameters={},
            input_hash=self._hash_image(img),
            output_hash=self._hash_image(output),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def augment_view(
        self,
        img: Image.Image,
        record_id: str,
        view_id: int = 0,
        epoch: int = 0,
        run_seed: Optional[int] = None,
        worker_id: int = 0,
    ) -> Tuple[Image.Image, AugmentationMetadata]:
        """Apply the augmentation pipeline with a fully provenance-recorded,
        replayable seed derived from (run_seed, epoch, record_id, view_id,
        config.version).

        Unlike `__call__`, this method does not mutate `self._rng` / the
        running call sequence: it builds a fresh, independent
        `numpy.random.Generator` from the derived seed, so:
          - the same (run_seed, epoch, record_id, view_id, version) always
            reproduces the same output and the same recorded parameters
            (replay), independent of how many other calls happened first;
          - different `view_id` values for the same record/epoch produce
            different (but both valid) augmented views, which is what a
            contrastive-learning pair needs.

        Worker-count invariance: this method's output depends only on the
        arguments listed above, never on `worker_id` beyond what the
        caller explicitly passes in -- it is NOT derived from however many
        dataloader workers happen to be running. If a caller wants
        per-worker variation, it must pass a deliberate `worker_id`; this
        implementation does not assume invariance across worker counts
        beyond that explicit, documented contract.
        """
        effective_seed = self.derive_seed(
            run_seed=run_seed if run_seed is not None else self.seed,
            epoch=epoch,
            worker_id=worker_id,
            sample_id=record_id,
            config_version=self.config.version,
            view_id=view_id,
        )
        local_rng = np.random.default_rng(effective_seed)

        saved_rng, saved_count = self._rng, self._call_count
        self._rng = local_rng
        try:
            input_hash = self._hash_image(img)
            result, params = self._apply_all(img)
            output_hash = self._hash_image(result)
        finally:
            self._rng, self._call_count = saved_rng, saved_count

        metadata = AugmentationMetadata(
            seed=effective_seed,
            config_version=self.config.version,
            parameters=params,
            input_hash=input_hash,
            output_hash=output_hash,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return result, metadata

    @staticmethod
    def _hash_image(img: Image.Image) -> str:
        """Stable content hash of a PIL image (pixels + mode + size)."""
        arr = np.asarray(img)
        hasher = hashlib.sha256()
        hasher.update(img.mode.encode())
        hasher.update(str(img.size).encode())
        hasher.update(arr.tobytes())
        return hasher.hexdigest()

    def _apply_all(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Run the full augmentation sequence using `self._rng`, returning
        both the result and the sampled-parameter dict (the logic
        `__call__` already had, factored out so `augment_view` can reuse
        it against a local, non-shared RNG instance)."""
        result = img.copy()
        params: Dict[str, Any] = {}

        if self.config.random_crop:
            result, crop_params = self._random_crop(result)
            params.update(crop_params)

        if self.config.rotation_range > 0:
            result, rot_params = self._rotate(result)
            params.update(rot_params)

        if self.config.horizontal_flip:
            flip_decision = self._rng.random() < 0.5
            params["horizontal_flip"] = flip_decision
            if flip_decision:
                result = result.transpose(Image.FLIP_LEFT_RIGHT)

        result, bright_params = self._adjust_brightness(result)
        params.update(bright_params)

        result, contrast_params = self._adjust_contrast(result)
        params.update(contrast_params)

        result, sat_params = self._adjust_saturation(result)
        params.update(sat_params)

        if self._rng.random() < self.config.blur_probability:
            result, blur_params = self._add_blur(result)
            params.update(blur_params)

        if self._rng.random() < self.config.noise_probability:
            result, noise_params = self._add_noise(result)
            params.update(noise_params)

        if self._rng.random() < self.config.compression_probability:
            result, comp_params = self._add_compression_artifact(result)
            params.update(comp_params)

        if self.config.stain_perturbation:
            result, stain_params = self._perturb_stain(result)
            params.update(stain_params)

        self._call_count += 1
        return result, params

    def reset(self) -> None:
        """Reset the RNG to initial seed for reproducible sequences."""
        self._rng = np.random.default_rng(self.seed)
        self._call_count = 0

    def _random_crop(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Apply random crop."""
        width, height = img.size
        scale = self._rng.uniform(*self.config.crop_scale)
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        left = int(self._rng.integers(0, width - new_width + 1))
        top = int(self._rng.integers(0, height - new_height + 1))

        params = {
            "crop_scale": float(scale),
            "crop_left": left,
            "crop_top": top,
            "crop_width": new_width,
            "crop_height": new_height,
        }
        return img.crop((left, top, left + new_width, top + new_height)), params

    def _rotate(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Apply random rotation."""
        angle = float(self._rng.uniform(-self.config.rotation_range, self.config.rotation_range))
        params = {"rotation_angle": angle}
        return img.rotate(angle, resample=Image.BILINEAR, expand=False), params

    def _adjust_brightness(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Adjust brightness."""
        factor = float(self._rng.uniform(*self.config.brightness_range))
        params = {"brightness_factor": factor}
        if abs(factor - 1.0) < 0.01:
            return img, params
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor), params

    def _adjust_contrast(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Adjust contrast."""
        factor = float(self._rng.uniform(*self.config.contrast_range))
        params = {"contrast_factor": factor}
        if abs(factor - 1.0) < 0.01:
            return img, params
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor), params

    def _adjust_saturation(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Adjust saturation."""
        factor = float(self._rng.uniform(*self.config.saturation_range))
        params = {"saturation_factor": factor}
        if abs(factor - 1.0) < 0.01:
            return img, params
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(factor), params

    def _add_blur(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Add Gaussian blur."""
        radius = float(self._rng.uniform(*self.config.blur_radius))
        params = {"blur_radius": radius}
        return img.filter(ImageFilter.GaussianBlur(radius=radius)), params

    def _add_noise(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Add Gaussian noise using the controlled RNG."""
        std = float(self._rng.uniform(*self.config.noise_std))
        params = {"noise_std": std}
        arr = np.array(img).astype(np.float64)
        noise = self._rng.normal(0, std, arr.shape)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy), params

    def _add_compression_artifact(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Add JPEG compression artifact."""
        quality = int(self._rng.integers(self.config.compression_quality[0], self.config.compression_quality[1] + 1))
        params = {"jpeg_quality": quality}
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB"), params

    def _perturb_stain(self, img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Apply conservative stain perturbation."""
        brightness_factor = float(self._rng.uniform(*self.config.stain_brightness_range))
        contrast_factor = float(self._rng.uniform(*self.config.stain_contrast_range))
        params = {
            "stain_brightness": brightness_factor,
            "stain_contrast": contrast_factor,
        }
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(brightness_factor)
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast_factor)
        return img, params

    @staticmethod
    def derive_seed(
        run_seed: int,
        epoch: int,
        worker_id: int,
        sample_id: str,
        config_version: str,
        view_id: int = 0,
    ) -> int:
        """Derive a deterministic seed for a specific sample/view.

        Uses SHA-256 for stable hashing (not Python's built-in hash(),
        which is salted per-process and not reproducible across runs).

        `view_id` defaults to 0 so existing callers that only need one
        deterministic seed per sample (not per contrastive view) are
        unaffected; passing distinct `view_id`s for the same sample is how
        a contrastive pipeline gets two different, each-reproducible,
        augmented views of the same underlying record.
        """
        key = f"{run_seed}:{epoch}:{worker_id}:{sample_id}:{view_id}:{config_version}"
        hash_bytes = hashlib.sha256(key.encode()).digest()
        return int.from_bytes(hash_bytes[:4], byteorder="big")


# Backward compatibility alias
AugmentationPipeline = Augmenter
