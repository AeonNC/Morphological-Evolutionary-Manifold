# MEM Software Requirements Specification

## 1. Introduction

### 1.1 Purpose
This SRS defines the software requirements for the MEM research framework.

### 1.2 Scope
MEM is a computational research framework for morphology-derived subpopulation mapping and simulated rare-cell detection. It is **not** a medical device, diagnostic system, or MRD assay.

### 1.3 Definitions
- **MEM:** Morphological Evolutionary Manifold
- **MCDS:** Morphological Clonal Diversity Score
- **TDA:** Topological Data Analysis
- **PHI:** Protected Health Information
- **OOD:** Out-of-Distribution
- **SplitLock:** Immutable split assignment record

## 2. Functional Requirements

### FR-001: Data Governance
- **Description:** The system shall validate all data sources before use.
- **Priority:** Critical
- **Acceptance:** All datasets have approved SOURCE_METADATA.

### FR-002: Privacy Protection
- **Description:** The system shall scan all inputs for PHI.
- **Priority:** Critical
- **Acceptance:** No PHI in approved data.

### FR-003: Leakage Prevention
- **Description:** The system shall prevent protected-group overlap across splits.
- **Priority:** Critical
- **Acceptance:** Zero protected-group overlaps.

### FR-004: Claim Linting
- **Description:** The system shall scan all outputs for prohibited claims.
- **Priority:** Critical
- **Acceptance:** No prohibited claims in final reports.

### FR-005: Fail-Closed Safety
- **Description:** The system shall stop on any validation failure.
- **Priority:** Critical
- **Acceptance:** No execution after validation failure.

### FR-006: Image Quality Control
- **Description:** The system shall validate image quality.
- **Priority:** High
- **Acceptance:** All images pass QC or are quarantined.

### FR-007: Stain Normalization
- **Description:** The system shall support Macenko/Reinhard/raw/augmentation stain handling.
- **Priority:** High
- **Acceptance:** All stain methods produce valid output.

### FR-008: YOLO Detection
- **Description:** The system shall detect blood cells using YOLO.
- **Priority:** High
- **Acceptance:** mAP50 ≥ 0.80 on validation set.

### FR-009: Patch Extraction
- **Description:** The system shall extract cell patches with provenance.
- **Priority:** High
- **Acceptance:** All patches have parent image ID and bounding box.

### FR-010: Morphology Embeddings
- **Description:** The system shall learn cell-level morphology embeddings.
- **Priority:** High
- **Acceptance:** Embeddings are deterministic given seed.

### FR-011: Global-Local Attention
- **Description:** The system shall implement GLA with gated fusion.
- **Priority:** Medium
- **Acceptance:** GLA produces valid output with gradient flow.

### FR-012: SupCon Loss
- **Description:** The system shall implement supervised contrastive loss.
- **Priority:** Medium
- **Acceptance:** SupCon loss is numerically stable.

### FR-013: Calibration
- **Description:** The system shall calibrate classifiers using validation-only temperature scaling.
- **Priority:** High
- **Acceptance:** ECE ≤ 0.05 on validation set.

### FR-014: Topology Analysis
- **Description:** The system shall compute persistent homology on embeddings.
- **Priority:** Medium
- **Acceptance:** Persistence diagrams are valid.

### FR-015: MCDS
- **Description:** The system shall compute MCDS with component reporting.
- **Priority:** Medium
- **Acceptance:** MCDS has all 5 components reported.

### FR-016: Anomaly Detection
- **Description:** The system shall implement Deep SVDD and baselines.
- **Priority:** High
- **Acceptance:** AUPRC ≥ 0.50 on validation mixtures.

### FR-017: Knowledge Graph
- **Description:** The system shall build a cohort-level biology prior graph.
- **Priority:** Medium
- **Acceptance:** Graph has all required node/edge types.

### FR-018: Reporting
- **Description:** The system shall generate reports with provenance.
- **Priority:** High
- **Acceptance:** All reports have run manifest and claim linter pass.

### FR-019: Reproducibility
- **Description:** The system shall produce deterministic results given seed.
- **Priority:** Critical
- **Acceptance:** Re-run produces identical hashes.

### FR-020: Streamlit Demo
- **Description:** The system shall provide a research-only demo.
- **Priority:** Medium
- **Acceptance:** Demo displays disclaimer and produces no diagnostic claims.

## 3. Non-Functional Requirements

### NFR-001: Performance
- Training: ≤ 24 hours per experiment on T4 GPU.
- Inference: ≤ 1 second per image.
- TDA: ≤ 5 minutes per group (≤ 1000 cells).

### NFR-002: Reliability
- Checkpoint recovery from interruption.
- Graceful degradation on resource exhaustion.

### NFR-003: Security
- No secrets in repository.
- No PHI in logs.
- Input validation on all external inputs.

### NFR-004: Maintainability
- Code coverage ≥ 80%.
- Documentation complete.
- Modular architecture.

### NFR-005: Portability
- Colab-compatible.
- CPU-compatible for smoke tests.
- Windows/Linux/macOS compatible.

## 4. Constraints

- Python 3.10+
- PyTorch ≥ 2.0
- No clinical data
- No clinical claims
- Research use only

## 5. Traceability

See [TRACEABILITY_MATRIX.csv](TRACEABILITY_MATRIX.csv).
