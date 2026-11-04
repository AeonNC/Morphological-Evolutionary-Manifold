# MEM Release Checklist

## Pre-Release Verification

### Gate Verification
- [ ] G0: Environment/Dependency Integrity — PASS
- [ ] G1: Dataset Source/License/Provenance/Schema — PASS
- [ ] G2: Privacy and Input Security — PASS
- [ ] G3: Duplicate/Near-Duplicate/Split Leakage — PASS
- [ ] G4: Preprocessing and Image QC — PASS
- [ ] G5: Training Safety/Reproducibility — PASS
- [ ] G6: Performance/Calibration/Robustness/Abstention — PASS
- [ ] G7: Topology Stability and Claim Scope — PASS
- [ ] G8: Rare-Cell Mixture/Threshold/Scope — PASS
- [ ] G9: Report/Citation/Claim/Provenance — PASS
- [ ] G10: Final Release Checklist — PASS

### Code Quality
- [ ] All unit tests pass
- [ ] All integration tests pass
- [ ] All red-team tests pass
- [ ] All smoke tests pass
- [ ] Code coverage ≥ 80%
- [ ] Linting passes (ruff, black, mypy)
- [ ] No secrets in repository
- [ ] No PHI in repository

### Documentation
- [ ] README.md complete
- [ ] Model card complete
- [ ] Data card complete
- [ ] API documentation complete
- [ ] Notebooks complete
- [ ] Manuscript template complete

### Reproducibility
- [ ] All runs have run manifests
- [ ] All artifacts have hashes
- [ ] All splits have SplitLocks
- [ ] All configs are versioned
- [ ] Re-run produces identical results

### Safety
- [ ] Claim linter passes on all outputs
- [ ] No prohibited claims in any output
- [ ] All reports have provenance
- [ ] All reports have uncertainty intervals
- [ ] All reports have disclaimer

## Release Approval

| Role | Name | Signature | Date |
|------|------|-----------|------|
| Principal Investigator | | | |
| Quality Assurance Lead | | | |
| Clinical Safety Officer | | | |
| Data Governance Officer | | | |
| Cybersecurity Engineer | | | |

## Release Status

- [ ] PASS
- [ ] PASS WITH DOCUMENTED LIMITATIONS
- [ ] BLOCKED

## Limitations

| Limitation | Description | Mitigation |
|------------|-------------|------------|
| TBD | TBD | TBD |

## Post-Release

- [ ] Monitor for issues
- [ ] Track model drift
- [ ] Schedule re-validation
- [ ] Update documentation
