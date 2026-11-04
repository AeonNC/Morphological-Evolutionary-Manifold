# MEM Quality Manual

## 1. Purpose

This Quality Manual defines the quality management system (QMS) for the Morphological Evolutionary Manifold (MEM) research framework. MEM is a computational research tool — **not a medical device, not a diagnostic system, not an MRD assay**.

## 2. Quality Policy

MEM is committed to:
- **Scientific integrity:** No fabricated data, labels, results, citations, or performance values.
- **Fail-closed safety:** Any validation failure stops execution and blocks downstream artifacts.
- **Reproducibility:** Every run is fully traceable with locked configurations and artifact hashes.
- **Privacy protection:** No PHI in data, logs, or outputs.
- **Claim discipline:** No prohibited claims without evidence-linked exceptions.

## 3. Quality Objectives

| Objective | Metric | Target |
|-----------|--------|--------|
| Data provenance | % datasets with approved SOURCE_METADATA | 100% |
| Leakage prevention | Protected-group overlaps | 0 |
| Privacy | PHI detections in approved data | 0 |
| Reproducibility | Re-run hash match rate | 100% |
| Claim compliance | Prohibited claims in final reports | 0 |
| Test coverage | Line coverage | ≥ 80% |
| Gate pass rate | Gates passed on first attempt | ≥ 90% |

## 4. Quality Management System Structure

```
quality/
├── QUALITY_MANUAL.md          # This document
├── RISK_MANAGEMENT_PLAN.md    # Risk register and mitigation
├── HAZARD_ANALYSIS.md         # Hazard identification
├── THREAT_MODEL.md            # Security threat model
├── DATA_GOVERNANCE_PLAN.md    # Data governance procedures
├── PRIVACY_AND_DEIDENTIFICATION.md
├── MODEL_CHANGE_CONTROL.md    # Model versioning and change control
├── VALIDATION_MASTER_PLAN.md  # Validation strategy
├── SOFTWARE_REQUIREMENTS_SPECIFICATION.md
├── TRACEABILITY_MATRIX.csv    # Requirement-to-test traceability
├── CONTROL_EVIDENCE_MATRIX.csv # Control-to-evidence traceability
├── RELEASE_CHECKLIST.md       # Final release checklist
├── INCIDENT_RESPONSE_PLAN.md  # Incident handling
├── MONITORING_AND_DRIFT_PLAN.md
├── FAIRNESS_AND_EQUITY_PLAN.md
├── HUMAN_FACTORS_AND_UI_SAFETY.md
├── SECURITY_PLAN.md
├── THIRD_PARTY_DEPENDENCY_POLICY.md
└── STANDARD_OPERATING_PROCEDURES/
```

## 5. Roles and Responsibilities

| Role | Responsibilities |
|------|-----------------|
| Principal Investigator | Scientific integrity, claim scope, final approval |
| Chief Scientific Officer | Research design, methodology review |
| Data Governance Officer | Data provenance, licensing, manifest approval |
| Clinical Safety Officer | Safety gate enforcement, incident response |
| Medical-AI Architect | Model architecture, claim firewall |
| Senior Python/PyTorch Engineer | Code quality, training safety |
| MLOps Engineer | Reproducibility, artifact integrity, deployment |
| Biostatistician | Split design, calibration, statistical validity |
| Cybersecurity Engineer | Security controls, vulnerability management |
| Quality Assurance Lead | QMS maintenance, audit, release gates |
| Red-Team Reviewer | Adversarial testing, failure mode analysis |

## 6. Quality Gates

MEM implements 11 quality gates (G0–G10). A later gate may never bypass an earlier failed gate.

| Gate | Name | Blocking Conditions |
|------|------|---------------------|
| G0 | Environment/Dependency Integrity | Unpinned deps, vulnerabilities, secrets |
| G1 | Dataset Source/License/Provenance | Unverified source, missing license |
| G2 | Privacy & Input Security | PHI detected, unsafe input |
| G3 | Duplicate/Leakage | Any protected-group overlap |
| G4 | Preprocessing & Image QC | Failed QC, preprocessing leakage |
| G5 | Training Safety/Reproducibility | Non-deterministic, checkpoint mismatch |
| G6 | Performance/Calibration/Robustness | Failed calibration, OOD collapse |
| G7 | Topology Stability & Claim Scope | Unstable TDA, prohibited claims |
| G8 | Rare-Cell Mixture/Threshold/Scope | Mixture reuse, threshold leakage |
| G9 | Report/Citation/Claim/Provenance | Missing CI, stale metrics, bad claims |
| G10 | Final Release Checklist | Any gate failed |

## 7. Document Control

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 0.1.0 | 2026-10-06 | MEM Research Team | Initial release |

## 8. Review and Approval

This Quality Manual must be reviewed and approved by:
- [ ] Principal Investigator
- [ ] Quality Assurance Lead
- [ ] Clinical Safety Officer
- [ ] Data Governance Officer
