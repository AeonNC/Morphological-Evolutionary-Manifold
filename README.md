# Morphological Evolutionary Manifold (MEM)

## A Unified Framework for Clonal Diversity Mapping and Minimal Residual Disease Detection in Leukemia

> **Research Use Only.** MEM is a computational research framework and is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or minimal/measurable residual disease reporting.

---

## Overview

MEM is a hierarchical computational hematology research framework that:

1. **Detects and localizes** blood cells in full-field smear images using YOLO.
2. **Learns robust morphology embeddings** using Vision Transformers, Global-Local Attention, and supervised contrastive learning.
3. **Maps morphology-derived subpopulations** using persistent homology and graph analysis.
4. **Computes an exploratory Morphological Clonal Diversity Score (MCDS)** — *exploratory morphology-derived proxy; not molecularly validated*.
5. **Detects rare leukemia-like cells** under controlled low-prevalence conditions using Deep SVDD and comparative anomaly methods.
6. **Links morphology to biology** via a cohort-level prior knowledge graph.

## Scientific Scope

| Capability | Status | Claim Scope |
|------------|--------|-------------|
| Blood-cell detection | Research | Full-field localization |
| Morphology embeddings | Research | Representation learning |
| AML/ALL classification | Research | Morphology-associated |
| Morphological subpopulations | Research | Computational descriptors |
| MCDS | Exploratory | *Not molecularly validated* |
| Rare-cell detection | Simulated | *Not clinical MRD* |
| Biological priors | Cohort-level | *Not patient-specific* |

## Quick Start

```bash
# Clone repository
git clone https://github.com/MEM-Research/MEM.git
cd MEM

# Install dependencies
pip install -e ".[dev]"

# Run smoke tests (CPU-only, no downloads)
make smoke

# Run full test suite
make test

# Verify safety gates
make verify-safety

# Launch research-only demo
python -m mem.cli launch-demo
```

## Repository Structure

```
MEM/
├── quality/          # Quality management system
├── configs/           # YAML configurations
├── src/mem/          # Source code
├── tests/            # Test suite
├── notebooks/        # Colab notebooks
├── scripts/          # Utility scripts
├── docs/             # Documentation
└── outputs/          # Generated artifacts
```

## Quality Gates

MEM implements 11 quality gates (G0–G10) that must pass before any result is reported:

- **G0:** Environment/dependency integrity
- **G1:** Dataset source/license/provenance/schema approval
- **G2:** Privacy and input-security approval
- **G3:** Duplicate, near-duplicate, and split-leakage approval
- **G4:** Preprocessing and image-QC approval
- **G5:** Training safety/reproducibility approval
- **G6:** Performance/calibration/robustness/abstention approval
- **G7:** Topology stability and claim-scope approval
- **G8:** Rare-cell mixture/threshold/scope approval
- **G9:** Report/citation/claim/provenance approval
- **G10:** Final release checklist approval

## Claim Linter

MEM includes an automated claim linter that scans all outputs for prohibited claims:

```bash
python -m mem.cli claim-lint --config configs/base.yaml
```

Prohibited without evidence-linked exception:
- "MRD-positive" / "MRD-negative" / "clinical MRD result"
- "genomic clone" / "clone count" / "phylogeny" / "clonal lineage"
- "mutation detected" (without registered molecular ground truth)
- "diagnosis" (without clinical validation)

## Fail-Closed Architecture

MEM fails closed. If any validation fails:

1. Execution stops immediately.
2. Non-zero error code returned.
3. Structured failure artifact logged.
4. Downstream artifacts marked invalid.
5. Invalid data quarantined.
6. Model training/evaluation/report blocked.
7. No silent fallback substitution.
8. Explicit re-validation required after repair.

## License

See [LICENSE](LICENSE). Research use only.

## Citation

See [CITATION.cff](CITATION.cff).

## Disclaimer

> **Research Use Only.** MEM is a computational research framework and is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or minimal/measurable residual disease reporting.
