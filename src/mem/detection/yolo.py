"""Backward-compatible thin wrapper around ``mem.detection.backend``.

This module used to eagerly import ``torch``/``ultralytics`` at module scope
and construct a real ``ultralytics.YOLO`` model (triggering an automatic
weights download from the Ultralytics hub) inside ``__init__`` -- meaning
simply constructing a ``MEMDetector`` with no arguments, or importing this
module while any caller imported the top-level ``mem`` package, could (a)
break ``import mem``/CLI help without torch+ultralytics installed and (b)
silently download real pretrained model weights over the network with no
source/hash verification, both of which are prohibited.

``MEMDetector`` is now a lazy-loading compatibility shim that delegates to
``mem.detection.backend.UltralyticsYOLODetector``: no model is loaded (and no
network access occurs) until ``detect()``/``save_model()``/``load_model()``
is actually called, and the public ``detect()`` return shape (a list of
dicts with "bbox"/"class"/"confidence"/"class_name" keys) is preserved for
existing callers (``mem.detection.pipeline``, ``scripts/run_smoke_test.py``).

Prefer calling ``mem.detection.backend.create_detector(...)`` directly in new
code; use ``backend="mock"`` for any test or CI path that must not touch the
network or real weights.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from mem.detection.backend import DetectorConfig, UltralyticsYOLODetector


class MEMDetector:
    """Lazy, config-validated wrapper around the real Ultralytics backend.

    No model is constructed, and no weights file is read or downloaded,
    until the first call to ``detect()``, ``save_model()``, or
    ``load_model()``.
    """

    def __init__(self, model_path: Optional[str] = None, model_variant: str = "yolo11n.pt"):
        self.model_variant = model_variant
        self.model_path = model_path
        config = DetectorConfig(model_name=model_path or model_variant)
        self._backend = UltralyticsYOLODetector(config)

    def detect(self, image_path: Path, conf_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """Detect cells in an image; returns a list of bounding-box dicts.

        Loads the underlying model (and, for a real backend, may touch the
        network to fetch declared weights) only at this point, not at
        construction time.
        """
        self._backend.config.confidence_threshold = conf_threshold
        detections = self._backend.predict(Path(image_path))
        return [
            {
                "bbox": d.bbox_xyxy,
                "class": d.class_id,
                "confidence": d.confidence,
                "class_name": d.class_name,
            }
            for d in detections
        ]

    def save_model(self, path: Path) -> None:
        self._backend._load_model()
        self._backend._model.save(path)

    def load_model(self, path: Path) -> None:
        YOLO = self._backend._import_ultralytics()
        self._backend._model = YOLO(path)
        self._backend._model_loaded = True
        self._backend._model_actual_name = str(path)
