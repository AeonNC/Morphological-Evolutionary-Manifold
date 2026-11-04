# MEM Data Governance Plan

## 1. Purpose

This Data Governance Plan defines how data is acquired, validated, stored, and used in the MEM research framework. It ensures that all data is properly licensed, de-identified, and used only for permitted research purposes.

## 2. Data Governance Principles

1. **Provenance:** Every dataset must have verified source metadata.
2. **Licensing:** Every dataset must have a known license.
3. **Privacy:** No PHI in any data, logs, or outputs.
4. **Integrity:** All files must have verified hashes.
5. **Minimization:** Only data needed for stated research purpose is used.
6. **Transparency:** All data use is documented and auditable.

## 3. Data Lifecycle

```
[Acquire] → [Verify] → [Validate] → [Privacy Scan] → [Manifest] → [Use] → [Archive/Delete]
```

### 3.1 Acquire
- Download from official source only.
- Record download date, URL, and method.
- Never use unknown-provenance mirrors.

### 3.2 Verify
- Verify source URL matches expected.
- Verify file hashes match expected.
- Verify image/label counts match expected.

### 3.3 Validate
- Validate schema (SOURCE_METADATA.json).
- Validate image format and integrity.
- Validate label mapping.

### 3.4 Privacy Scan
- Scan filenames for PHI patterns.
- Scan metadata for PHI patterns.
- Scan EXIF for PHI patterns.
- Quarantine any PHI-containing files.

### 3.5 Manifest
- Create master manifest with all required fields.
- Record all provenance information.
- Record split assignment.

### 3.6 Use
- Use only for permitted research purposes.
- Never use for prohibited purposes.
- Document all use in run manifest.

### 3.7 Archive/Delete
- Archive data per retention policy.
- Delete data when no longer needed.
- Document all deletions.

## 4. Dataset Registry

| Dataset | Source | License | Status | Approved By |
|---------|--------|---------|--------|-------------|
| TXL-PBC | TBA | TBA | Pending | Data Governance Officer |
| WBCAtt | TBA | TBA | Pending | Data Governance Officer |
| AML-Cytomorphology_LMU | TBA | TBA | Pending | Data Governance Officer |
| C-NMC 2019 | TBA | TBA | Pending | Data Governance Officer |
| ALL-IDB1 | TBA | TBA | Pending access | Data Governance Officer |
| ALL-IDB2 | TBA | TBA | Pending access | Data Governance Officer |
| AML-Cytomorphology_MLL_Helmholtz | TBA | TBA | Pending approval | Data Governance Officer |
| Mixed leukemia HPF | TBA | TBA | Conditional | Data Governance Officer |

## 5. Data Quality Standards

| Standard | Requirement | Verification |
|----------|-------------|--------------|
| Image integrity | All images decode successfully | PIL/OpenCV validation |
| Label integrity | All labels match schema | Schema validation |
| Count integrity | Observed = expected counts | Count audit |
| Hash integrity | All hashes match | SHA256 verification |
| Privacy | No PHI detected | Privacy scanner |
| Provenance | Source verified | SOURCE_METADATA validation |

## 6. Data Quarantine

Data is quarantined when:
- Source is unverified.
- License is unknown.
- PHI is detected.
- File is corrupted.
- Label is unknown/malformed.
- Hash mismatch.
- Duplicate conflict.

Quarantined data is:
- Moved to `data/quarantine/`.
- Documented in quarantine report.
- Never used in training/evaluation.
- Requires explicit re-validation to unquarantine.

## 7. Data Retention

| Data Type | Retention | Action After |
|-----------|-----------|--------------|
| Raw data | Duration of project + 2 years | Delete or archive |
| Processed data | Duration of project | Delete |
| Manifests | Permanent | Archive |
| Logs | Duration of project + 1 year | Delete |
| Checkpoints | Duration of project | Delete |

## 8. Data Governance Roles

| Role | Responsibilities |
|------|-----------------|
| Data Governance Officer | Data approval, quarantine decisions |
| Principal Investigator | Final data use approval |
| Cybersecurity Officer | Privacy and security validation |
| Quality Assurance Lead | Data quality audit |

## 9. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Dataset approval | Per dataset | Data Governance Officer |
| Data quality audit | Per experiment | Quality Assurance Lead |
| Data governance review | Monthly | Data Governance Officer |
