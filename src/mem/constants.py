"""Constants for MEM."""

# Protected split hierarchy (in order of precedence)
PROTECTED_SPLIT_HIERARCHY = [
    "patient_id",
    "subject_id",
    "specimen_id",
    "slide_id",
    "parent_image_id",
    "duplicate_cluster_id",
    "near_duplicate_cluster_id",
    "image_id",
]

# Research-only disclaimer
DISCLAIMER = (
    "Research Use Only. MEM is a computational research framework and is not "
    "validated for clinical diagnosis, treatment selection, molecular profiling, "
    "clonal lineage reconstruction, or minimal/measurable residual disease reporting."
)

# Alias for backward compatibility
RESEARCH_DISCLAIMER = DISCLAIMER

# Quality gate definitions
GATE_DEFINITIONS = {
    "G0": "Environment/Dependency Integrity",
    "G1": "Dataset Source/License/Provenance/Schema",
    "G2": "Privacy and Input Security",
    "G3": "Duplicate/Near-Duplicate/Split Leakage",
    "G4": "Preprocessing and Image QC",
    "G5": "Training Safety/Reproducibility",
    "G6": "Performance/Calibration/Robustness/Abstention",
    "G7": "Topology Stability and Claim Scope",
    "G8": "Rare-Cell Mixture/Threshold/Scope",
    "G9": "Report/Citation/Claim/Provenance",
    "G10": "Final Release Checklist",
}
