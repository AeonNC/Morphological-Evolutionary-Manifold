"""Re-export of the canonical calibration implementation.

``mem.embeddings.calibration`` previously held a second, independent
``TemperatureScaler`` that never actually fit anything (``fit()`` hardcoded
``self.temperature = torch.tensor(1.2)`` regardless of its inputs) plus an
``EmbeddingCalibrator.generate_embeddings()`` that returned
``np.random.randn(100, 128)`` labeled "MOCK: Returns random embeddings for
smoke run." The real, validation-only-fit-guarded implementation has always
lived in :mod:`mem.evaluation.calibration`; this module now re-exports it so
that ``TemperatureScaler`` means the same real class everywhere in the
codebase. See ``docs/DECISIONS.md`` (Stage 5) for the full rationale.

``EmbeddingCalibrator`` is removed outright: its only behavior was the mock
random-embedding generator above, and real embedding generation already has
a correct implementation in :class:`mem.embeddings.extract.EmbeddingExtractor`
(forward pass through a real model, not synthesized). Its one caller,
``scripts/run_research_results.py``, will now raise ``ImportError`` until
that script is rewired onto ``EmbeddingExtractor`` — intentional fail-closed
behavior, not a regression to silently work around (that script was already
broken by the Stage 3 ``PreprocessingPipeline.run_qc()`` signature change).
"""
from __future__ import annotations

from mem.evaluation.calibration import CalibrationFitGuard, TemperatureScaler

__all__ = ["CalibrationFitGuard", "TemperatureScaler"]
