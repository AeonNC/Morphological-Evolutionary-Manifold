"""Detector backend abstraction.

Defines the protocol for detector backends and provides a mockable interface.
Ultralytics is lazily imported only when actually needed.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    """Single detection result."""
    bbox_xyxy: List[float]  # [x1, y1, x2, y2] in pixel coordinates
    class_id: int
    class_name: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox_xyxy": self.bbox_xyxy,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Detection":
        return cls(
            bbox_xyxy=data["bbox_xyxy"],
            class_id=data["class_id"],
            class_name=data["class_name"],
            confidence=data["confidence"],
        )


@dataclass
class DetectorConfig:
    """Configuration for detector backend."""
    model_name: str = "yolo11n.pt"
    fallback_model_name: Optional[str] = None
    allow_fallback: bool = False
    pretrained: bool = True
    image_size: int = 640
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.5
    device: str = "auto"
    max_detections: int = 300

    def validate(self) -> None:
        """Validate configuration."""
        if self.confidence_threshold < 0 or self.confidence_threshold > 1:
            raise ValueError(f"confidence_threshold must be in [0, 1], got {self.confidence_threshold}")
        if self.iou_threshold < 0 or self.iou_threshold > 1:
            raise ValueError(f"iou_threshold must be in [0, 1], got {self.iou_threshold}")
        if self.image_size < 32 or self.image_size > 4096:
            raise ValueError(f"image_size must be in [32, 4096], got {self.image_size}")


class DetectorBackend(ABC):
    """Abstract base class for detector backends."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.config.validate()
        self._model: Any = None
        self._model_loaded = False
        self._model_actual_name: str = ""

    @abstractmethod
    def train(self, data_yaml: str, epochs: int = 100, **kwargs) -> Dict[str, Any]:
        """Train the detector.

        Args:
            data_yaml: Path to YOLO dataset.yaml file.
            epochs: Number of training epochs.
            **kwargs: Additional training arguments.

        Returns:
            Training results dictionary.
        """
        pass

    @abstractmethod
    def validate(self, data_yaml: str, **kwargs) -> Dict[str, Any]:
        """Validate the detector.

        Args:
            data_yaml: Path to YOLO dataset.yaml file.
            **kwargs: Additional validation arguments.

        Returns:
            Validation results dictionary.
        """
        pass

    @abstractmethod
    def predict(self, image_path: Path, **kwargs) -> List[Detection]:
        """Run inference on an image.

        Args:
            image_path: Path to image file.
            **kwargs: Additional inference arguments.

        Returns:
            List of Detection objects.
        """
        pass

    @abstractmethod
    def export(self, output_dir: Path, run_id: str) -> None:
        """Export predictions.

        Args:
            output_dir: Output directory.
            run_id: Run identifier.
        """
        pass

    def get_model_info(self) -> Dict[str, str]:
        """Get information about the loaded model.

        `requested_vs_actual_mismatch` is explicit and always present (not
        silently dropped) so a caller that loaded a fallback architecture
        cannot mistake it for having loaded what it asked for.
        """
        actual = self._model_actual_name or self.config.model_name
        return {
            "model_requested": self.config.model_name,
            "model_actual": actual,
            "loaded": str(self._model_loaded),
            "requested_vs_actual_mismatch": str(actual != self.config.model_name),
        }


class UltralyticsYOLODetector(DetectorBackend):
    """Ultralytics YOLO detector backend with lazy imports.

    Ultralytics and torch are imported only when train/validate/predict is called.
    """

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        super().__init__(config or DetectorConfig())
        self._yolo_class = None

    def _import_ultralytics(self):
        """Lazy import ultralytics.

        Returns:
            The ultralytics.YOLO class.

        Raises:
            ImportError: If ultralytics is not installed.
        """
        if self._yolo_class is None:
            try:
                from ultralytics import YOLO
                self._yolo_class = YOLO
            except ImportError as e:
                raise ImportError(
                    "Ultralytics is required for YOLO detection but is not installed. "
                    "Install it with: pip install ultralytics"
                ) from e
        return self._yolo_class

    def _load_model(self) -> None:
        """Load the YOLO model if not already loaded."""
        if self._model_loaded:
            return

        YOLO = self._import_ultralytics()

        # No silent fallback to a different architecture: the requested
        # model is loaded, or loading fails loudly. A fallback model is
        # only ever tried if the caller explicitly opted in via
        # `allow_fallback=True` (and `fallback_model_name` is set), and the
        # resulting `_model_actual_name` always records which one actually
        # loaded so callers can detect a requested-vs-actual mismatch
        # (see `get_model_info`) rather than it being silently swallowed.
        model_name = self.config.model_name
        try:
            self._model = YOLO(model_name)
            self._model_actual_name = model_name
        except Exception as e:
            if not self.config.allow_fallback or not self.config.fallback_model_name:
                raise RuntimeError(
                    f"Failed to load requested YOLO model '{model_name}'. "
                    f"Set allow_fallback=True and fallback_model_name to permit "
                    f"falling back to a different architecture, or fix the model name."
                ) from e
            fallback = self.config.fallback_model_name
            try:
                self._model = YOLO(fallback)
                self._model_actual_name = fallback
            except Exception:
                raise RuntimeError(
                    f"Failed to load YOLO model '{model_name}' and fallback '{fallback}'. "
                    f"Ensure ultralytics is installed and model names are valid."
                ) from e

        self._model_loaded = True

    def train(self, data_yaml: str, epochs: int = 100, **kwargs) -> Dict[str, Any]:
        """Train the detector using Ultralytics."""
        self._load_model()

        # Set training arguments
        train_args = {
            "data": data_yaml,
            "epochs": epochs,
            "imgsz": self.config.image_size,
            "conf": self.config.confidence_threshold,
            "iou": self.config.iou_threshold,
            "max_det": self.config.max_detections,
            "device": self.config.device if self.config.device != "auto" else None,
            **kwargs,
        }

        results = self._model.train(**train_args)

        # Extract metrics
        metrics = {}
        if hasattr(results, "results_dict"):
            metrics = results.results_dict
        elif isinstance(results, dict):
            metrics = results

        return {
            "status": "completed",
            "model_actual": self._model_actual_name,
            "metrics": metrics,
            "train_args": {k: str(v) for k, v in train_args.items()},
        }

    def validate(self, data_yaml: str, **kwargs) -> Dict[str, Any]:
        """Validate the detector using Ultralytics."""
        self._load_model()

        val_args = {
            "data": data_yaml,
            "imgsz": self.config.image_size,
            "conf": self.config.confidence_threshold,
            "iou": self.config.iou_threshold,
            "device": self.config.device if self.config.device != "auto" else None,
            **kwargs,
        }

        results = self._model.val(**val_args)

        # Extract metrics
        metrics = {}
        if hasattr(results, "results_dict"):
            metrics = results.results_dict
        elif hasattr(results, "box"):
            # Extract from Metrics object
            box_metrics = results.box
            metrics = {
                "map50": float(box_metrics.map50) if hasattr(box_metrics, "map50") else None,
                "map75": float(box_metrics.map75) if hasattr(box_metrics, "map75") else None,
                "map": float(box_metrics.map) if hasattr(box_metrics, "map") else None,
                "precision": float(box_metrics.mp) if hasattr(box_metrics, "mp") else None,
                "recall": float(box_metrics.mr) if hasattr(box_metrics, "mr") else None,
            }

        return {
            "status": "completed",
            "model_actual": self._model_actual_name,
            "metrics": metrics,
        }

    def predict(self, image_path: Path, **kwargs) -> List[Detection]:
        """Run inference on an image.

        Args:
            image_path: Path to image file.
            **kwargs: Additional inference arguments.

        Returns:
            List of Detection objects.
        """
        self._load_model()

        results = self._model.predict(
            source=str(image_path),
            conf=self.config.confidence_threshold,
            verbose=False,
            **kwargs,
        )

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                cls_id = int(boxes.cls[i].cpu().numpy())
                conf = float(boxes.conf[i].cpu().numpy())
                class_name = result.names.get(cls_id, f"class_{cls_id}")

                detections.append(Detection(
                    bbox_xyxy=xyxy,
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=conf,
                ))

        return detections

    def export(self, output_dir: Path, run_id: str) -> None:
        """Export predictions to JSONL.

        Args:
            output_dir: Output directory.
            run_id: Run identifier.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        # Predictions are stored per-image during predict() calls
        # This method exports any accumulated state
        import json
        info = {
            "run_id": run_id,
            "model_info": self.get_model_info(),
            "config": {
                "model_name": self.config.model_name,
                "image_size": self.config.image_size,
                "confidence_threshold": self.config.confidence_threshold,
                "iou_threshold": self.config.iou_threshold,
            },
        }
        (output_dir / "detector_info.json").write_text(json.dumps(info, indent=2, default=str))


class MockDetector(DetectorBackend):
    """Mock detector for testing without Ultralytics.

    Returns predefined or randomly generated detections.
    """

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        mock_detections: Optional[List[Detection]] = None,
    ) -> None:
        super().__init__(config or DetectorConfig())
        self._mock_detections = mock_detections or []
        self._model_loaded = True
        self._model_actual_name = "mock_detector"

    def train(self, data_yaml: str, epochs: int = 100, **kwargs) -> Dict[str, Any]:
        """Mock training."""
        return {
            "status": "mock_completed",
            "model_actual": self._model_actual_name,
            "metrics": {"note": "mock training did not occur"},
            "train_args": {"data": data_yaml, "epochs": epochs},
        }

    def validate(self, data_yaml: str, **kwargs) -> Dict[str, Any]:
        """Mock validation."""
        return {
            "status": "mock_completed",
            "model_actual": self._model_actual_name,
            "metrics": {"note": "mock validation did not occur"},
        }

    def predict(self, image_path: Path, **kwargs) -> List[Detection]:
        """Return mock detections."""
        return list(self._mock_detections)

    def export(self, output_dir: Path, run_id: str) -> None:
        """Mock export."""
        output_dir.mkdir(parents=True, exist_ok=True)
        import json
        info = {
            "run_id": run_id,
            "model_info": self.get_model_info(),
            "mock": True,
        }
        (output_dir / "detector_info.json").write_text(json.dumps(info, indent=2, default=str))


def create_detector(config: Optional[DetectorConfig] = None, backend: str = "ultralytics") -> DetectorBackend:
    """Factory function to create a detector backend.

    Args:
        config: Detector configuration.
        backend: Backend type ("ultralytics" or "mock").

    Returns:
        DetectorBackend instance.

    Raises:
        ValueError: If backend type is unknown.
    """
    if backend == "ultralytics":
        return UltralyticsYOLODetector(config)
    elif backend == "mock":
        return MockDetector(config)
    else:
        raise ValueError(f"Unknown detector backend: {backend}")
