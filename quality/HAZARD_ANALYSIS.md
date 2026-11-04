# MEM Hazard Analysis

## 1. Purpose

This Hazard Analysis identifies potential hazards in the MEM research framework, their causes, consequences, and controls. It supports the fail-closed safety architecture.

## 2. Hazard Identification

| Hazard ID | Hazard | Cause | Consequence | Severity | Likelihood | Risk Level |
|-----------|--------|-------|-------------|----------|------------|------------|
| H001 | Patient data exposure | PHI in uploaded file/metadata | Privacy breach, legal liability | Critical | Low | Medium |
| H002 | Misdiagnosis from research output | User interprets demo as clinical | Delayed/inappropriate care | Critical | Medium | High |
| H003 | Data leakage inflates metrics | Split contamination | Invalid research conclusions | Critical | Medium | High |
| H004 | Genomic overclaim | Unpaired omics inference | Misleading science | Critical | Low | Medium |
| H005 | MRD overclaim | Simulated detection reported as clinical | Clinical harm if deployed | Critical | Medium | High |
| H006 | Model collapse (SVDD) | Degenerate embedding | False negatives in rare-cell detection | High | Medium | Medium |
| H007 | Gudhi OOM | Too many cells in TDA | System crash | Medium | Medium | Medium |
| H008 | Dependency vulnerability | Compromised package | Code execution, data exfiltration | High | Low | Medium |
| H009 | Checkpoint tampering | Modified weights | Silent model corruption | High | Low | Medium |
| H010 | Stain normalization failure | Excessive color shift | Garbage embeddings | Medium | Medium | Medium |
| H011 | Class imbalance | Minority class absent | Biased model | High | High | High |
| H012 | Calibration failure | Overconfident predictions | Misleading uncertainty | High | Medium | Medium |

## 3. Hazard Controls

### H001: Patient Data Exposure
- **Prevention:** Privacy scanner on all inputs, no clinical upload workflow
- **Detection:** Pattern matching for PHI in filenames, EXIF, metadata
- **Mitigation:** Quarantine + redact + block
- **Residual Risk:** Low — novel PHI patterns may evade detection

### H002: Misdiagnosis from Research Output
- **Prevention:** Persistent disclaimer, research-only UI, no diagnostic language
- **Detection:** Claim linter on all outputs
- **Mitigation:** Block report + require correction
- **Residual Risk:** Medium — user behavior outside system control

### H003: Data Leakage Inflates Metrics
- **Prevention:** Group-aware splitting, SplitLock
- **Detection:** Protected-group overlap audit
- **Mitigation:** New split + lock + re-run
- **Residual Risk:** Low — novel group IDs may evade

### H004: Genomic Overclaim
- **Prevention:** Claim linter, evidence-linked exceptions
- **Detection:** Automated scan for prohibited terms
- **Mitigation:** Block report + require correction
- **Residual Risk:** Medium — context-dependent claims

### H005: MRD Overclaim
- **Prevention:** Claim linter, simulated-only labeling
- **Detection:** Automated scan for "MRD-positive/negative"
- **Mitigation:** Block report + require correction
- **Residual Risk:** Medium — user may misrepresent outside system

### H006: Model Collapse (SVDD)
- **Prevention:** Variance floor, contamination check
- **Detection:** Collapse detector (all embeddings identical)
- **Mitigation:** Adjust hyperparameters + retrain
- **Residual Risk:** Medium — edge cases may evade

### H007: Gudhi OOM
- **Prevention:** Cell count limits, subsampling
- **Detection:** Memory monitoring
- **Mitigation:** Subsample + document
- **Residual Risk:** Medium — unexpected memory spikes

### H008: Dependency Vulnerability
- **Prevention:** Pin dependencies, SBOM
- **Detection:** Vulnerability scan (pip-audit, safety)
- **Mitigation:** Update + re-test
- **Residual Risk:** Medium — zero-day vulnerabilities

### H009: Checkpoint Tampering
- **Prevention:** Hash verification
- **Detection:** Checkpoint audit
- **Mitigation:** Re-train
- **Residual Risk:** Low — hash collision extremely unlikely

### H010: Stain Normalization Failure
- **Prevention:** Output range/shape validation
- **Detection:** Failure rate monitoring
- **Mitigation:** Fallback to raw + log
- **Residual Risk:** Medium — novel stain patterns

### H011: Class Imbalance
- **Prevention:** Stratified sampling
- **Detection:** Metric audit (per-class performance)
- **Mitigation:** Class weights + resampling
- **Residual Risk:** Medium — extreme imbalance

### H012: Calibration Failure
- **Prevention:** Temperature scaling on validation
- **Detection:** ECE audit
- **Mitigation:** Recalibrate
- **Residual Risk:** Low — distribution shift

## 4. Hazard Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| New hazard identification | Per stage | Clinical Safety Officer |
| Hazard control verification | Per release | Quality Assurance Lead |
| Full hazard analysis review | Monthly | Clinical Safety Officer |
