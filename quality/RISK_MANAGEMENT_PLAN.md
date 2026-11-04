# MEM Risk Management Plan

## 1. Purpose

This Risk Management Plan identifies, assesses, and mitigates risks associated with the MEM research framework. It follows a fail-closed philosophy: any risk that cannot be adequately mitigated blocks the affected process.

## 2. Risk Assessment Methodology

Risks are scored on three dimensions (1–5 scale):

| Dimension | 1 | 2 | 3 | 4 | 5 |
|-----------|---|---|---|---|---|
| **Severity** | Negligible | Minor | Moderate | Major | Critical |
| **Likelihood** | Rare | Unlikely | Possible | Likely | Almost Certain |
| **Detectability** | Very High | High | Medium | Low | Very Low |

**Risk Priority Number (RPN)** = Severity × Likelihood × (6 − Detectability)

| RPN Range | Risk Level | Action |
|-----------|-----------|--------|
| 1–20 | Low | Monitor |
| 21–60 | Medium | Mitigate |
| 61–100 | High | Mitigate + contingency |
| 101+ | Critical | Block + immediate action |

## 3. Risk Register

See the full risk register in the planning document (Section 3). Key critical risks:

| Risk ID | Threat | RPN | Level | Mitigation |
|---------|--------|-----|-------|------------|
| R001 | Unverified data source | 12 | Medium | SOURCE_METADATA validation |
| R004 | Label mismatch | 18 | Medium | Schema cross-check |
| R005 | Missing labels as negative | 18 | Medium | Null-forcing |
| R007 | Near-duplicate leakage | 18 | Medium | pHash audit |
| R008 | Patient leakage | 12 | Medium | Group-aware split |
| R013 | Topology misuse | 12 | Medium | Claim linter |
| R014 | MRD overclaim | 12 | Medium | Claim linter |
| R021 | OOD input | 18 | Medium | OOD detector |
| R022 | Domain shift | 24 | Medium | Multi-domain eval |
| R023 | Stain confounding | 24 | Medium | Stain normalization |
| R024 | Class imbalance | 27 | High | Stratified sampling |
| R032 | Colab interruption | 27 | High | Checkpointing |

## 4. Risk Mitigation Strategy

### 4.1 Data Risks (R001–R007)
- **Prevention:** SOURCE_METADATA schema, license verification, hash audit
- **Detection:** Automated provenance validation, duplicate detection
- **Mitigation:** Quarantine + block + re-validate

### 4.2 Leakage Risks (R008–R012)
- **Prevention:** Group-aware splitting, SplitLock
- **Detection:** Protected-group overlap audit
- **Mitigation:** New split + lock + re-run

### 4.3 Claim Risks (R013–R015)
- **Prevention:** Claim linter, evidence-linked exceptions
- **Detection:** Automated scan of all outputs
- **Mitigation:** Block report + require correction

### 4.4 Privacy/Security Risks (R016–R020)
- **Prevention:** Privacy scanner, secret scanner, input validation
- **Detection:** Pattern matching, vulnerability scan
- **Mitigation:** Quarantine + redact + rotate

### 4.5 Model Risks (R021–R028)
- **Prevention:** OOD detector, calibration, multi-seed analysis
- **Detection:** Robustness suite, stability audit
- **Mitigation:** Abstain + report limitations

### 4.6 Operational Risks (R029–R036)
- **Prevention:** Run manifest, artifact registry, change control
- **Detection:** Hash verification, re-run audit
- **Mitigation:** Regenerate + document

## 5. Residual Risk Acceptance

Residual risks are accepted only when:
1. The risk is documented with evidence.
2. The mitigation reduces risk to an acceptable level.
3. The residual risk is approved by the relevant owner.
4. The risk is reviewed at the specified frequency.

## 6. Risk Review Schedule

| Review | Frequency | Owner |
|--------|-----------|-------|
| Data risks | Per dataset | Data Governance Officer |
| Leakage risks | Per experiment | Biostatistician |
| Claim risks | Per report | Principal Investigator |
| Security risks | Weekly | Cybersecurity Engineer |
| Model risks | Per experiment | Medical-AI Architect |
| Operational risks | Per run | MLOps Engineer |
| Full risk register | Monthly | Quality Assurance Lead |

## 7. Escalation

Any risk that cannot be mitigated to an acceptable level must be escalated to:
1. Quality Assurance Lead
2. Clinical Safety Officer
3. Principal Investigator

If the Principal Investigator cannot resolve the risk, the affected process is blocked until the risk is resolved.
