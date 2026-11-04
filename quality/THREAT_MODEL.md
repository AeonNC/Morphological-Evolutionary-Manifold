# MEM Threat Model

## 1. Purpose

This Threat Model identifies potential adversaries, attack surfaces, and controls for the MEM research framework. It supports the cybersecurity and privacy controls.

## 2. Adversaries

| Adversary | Motivation | Capability | Threat |
|-----------|-----------|------------|--------|
| Accidental user | Misuse research output | Low | Interprets demo as clinical |
| External attacker | Data theft | Medium | Extracts training data from model |
| External attacker | Supply chain | High | Compromises dependency |
| Insider | Sabotage | High | Poisons training data |
| Insider | Negligence | Medium | Commits secrets to repo |
| Automated system | Resource exhaustion | Low | Decompression bomb, OOM |

## 3. Attack Surfaces

### 3.1 File Upload
- **Attack:** Malicious image (decompression bomb, path traversal)
- **Control:** Input validation, size limits, safe decode
- **Residual Risk:** Low

### 3.2 Dependency Install
- **Attack:** Typosquatting, malicious package
- **Control:** Pin + SBOM + hash verify
- **Residual Risk:** Medium

### 3.3 Model Checkpoint
- **Attack:** Tampered weights
- **Control:** Hash verification
- **Residual Risk:** Low

### 3.4 Git Repository
- **Attack:** Committed secrets
- **Control:** Pre-commit scanner
- **Residual Risk:** Low

### 3.5 Metadata
- **Attack:** PHI in filenames/EXIF
- **Control:** Privacy scanner
- **Residual Risk:** Medium

### 3.6 Split Logic
- **Attack:** Group leakage
- **Control:** SplitLock + audit
- **Residual Risk:** Low

### 3.7 Report
- **Attack:** Fabricated metrics
- **Control:** Claim linter + provenance
- **Residual Risk:** Low

## 4. Trust Boundaries

```
[Public Internet]
      │
      ▼
[Input Validation] ← Trust Boundary 1
      │
      ▼
[Privacy Scanner] ← Trust Boundary 2
      │
      ▼
[Quarantine]
      │
      ▼
[Approved Data] ← Trust Boundary 3
      │
      ▼
[Provenance Check]
      │
      ▼
[Manifest]
      │
      ▼
[SplitLock] ← Trust Boundary 4
      │
      ▼
[Training]
      │
      ▼
[Validation] ← Trust Boundary 5
      │
      ▼
[Calibration]
      │
      ▼
[Evaluation]
      │
      ▼
[Claim Linter] ← Trust Boundary 6
      │
      ▼
[Report]
```

## 5. Data Flow

```
[Public Dataset] → [Download] → [Verify Hash] → [Privacy Scan] → [Quarantine]
                                                                      ↓
[Approved Data] → [Manifest] → [SplitLock] → [Preprocessing] → [Training]
                                                                      ↓
[Validation] → [Calibration] → [Evaluation] → [Topology] → [Anomaly]
                                                                      ↓
[Claim Linter] → [Report] → [Release Gate]
```

## 6. Security Controls

| Control | Threat | Implementation | Verification |
|---------|--------|----------------|--------------|
| Input validation | Malicious file | `security/input_validation.py` | RT-A08–A11 |
| Privacy scanner | PHI exposure | `privacy/scanner.py` | RT-G01–G03 |
| Secret scanner | Secret exposure | `security/secrets.py` | RT-G04 |
| Dependency pin | Supply chain | `requirements.txt` + SBOM | RT-G06–G07 |
| Hash verification | Checkpoint tampering | `governance/provenance.py` | RT-A06 |
| SplitLock | Group leakage | `governance/safety.py` | RT-B01–B07 |
| Claim linter | Overclaim | `governance/claim_linter.py` | RT-F01–F04 |
| Path traversal | File system attack | `security/input_validation.py` | RT-G08 |
| Command injection | System attack | `security/input_validation.py` | RT-G09 |

## 7. Incident Response

See [INCIDENT_RESPONSE_PLAN.md](INCIDENT_RESPONSE_PLAN.md).

## 8. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Threat model update | Per stage | Cybersecurity Engineer |
| Control verification | Per release | Cybersecurity Engineer |
| Full threat model review | Monthly | Cybersecurity Engineer |
