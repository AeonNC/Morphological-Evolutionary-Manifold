"""Preprocessing module: image validation, QC, stain, augmentation, fit guard."""
from mem.preprocessing.image_validation import ImageValidator, SafeImageDecoder
from mem.preprocessing.qc import ImageQC, QCResult
from mem.preprocessing.augmentation import Augmenter, AugmentationConfig, AugmentationMetadata
from mem.preprocessing.fit_guard import FitGuard, FitGuardError, FitProvenance, StainReferenceGuard

# Backward compatibility
AugmentationPipeline = Augmenter

__all__ = [
    "ImageValidator",
    "SafeImageDecoder",
    "ImageQC",
    "QCResult",
    "Augmenter",
    "AugmentationConfig",
    "AugmentationMetadata",
    "FitGuard",
    "FitGuardError",
    "FitProvenance",
    "StainReferenceGuard",
    "AugmentationPipeline",
]
