# MEM Privacy and De-identification Plan

## 1. Purpose

This Privacy and De-identification Plan defines how MEM protects privacy and de-identifies data. MEM uses only public research data and does not accept clinical uploads.

## 2. Privacy Principles

1. **No clinical uploads:** MEM does not accept patient-identifiable or clinical data.
2. **Public data only:** Only publicly available, research-permitted datasets.
3. **PHI scanning:** All inputs are scanned for PHI patterns.
4. **EXIF stripping:** All derived images have EXIF stripped.
5. **No PHI in logs:** Logs never contain PHI or secrets.
6. **Quarantine:** PHI-containing files are quarantined.

## 3. PHI Patterns

The privacy scanner detects:

| Pattern | Example | Regex |
|---------|---------|-------|
| Name (fake/known) | "John Smith", "Patient: Jane" | Configurable list |
| Phone number | "+1-555-123-4567" | `\+\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}` |
| Email | "patient@email.com" | `[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}` |
| Address | "123 Main St" | `\d+\s+[A-Za-z]+\s+(St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard)` |
| Date of birth | "DOB: 01/01/1990" | `DOB[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}` |
| Medical record number | "MRN: 123456" | `MRN[:\s]*\d+` |
| Patient ID | "Patient ID: ABC123" | `Patient\s*ID[:\s]*\w+` |
| SSN | "123-45-6789" | `\d{3}-\d{2}-\d{4}` |

## 4. De-identification Procedures

### 4.1 Image De-identification
1. Strip EXIF metadata from all derived images.
2. Remove any embedded text annotations.
3. Verify no PHI in filename.

### 4.2 Metadata De-identification
1. Scan all metadata fields for PHI patterns.
2. Replace detected PHI with `[REDACTED]`.
3. Log redaction (without the PHI value).

### 4.3 Filename De-identification
1. Scan filenames for PHI patterns.
2. Rename files with PHI to safe identifiers.
3. Log renaming (without the PHI value).

## 5. Privacy Scanner

The privacy scanner (`src/mem/privacy/scanner.py`) implements:

```python
from mem.privacy.scanner import PrivacyScanner

scanner = PrivacyScanner()
result = scanner.scan_text("Patient: John Smith, DOB: 01/01/1990")
# result.detected = True
# result.matches = ["John Smith", "01/01/1990"]
# result.redacted = "Patient: [REDACTED], DOB: [REDACTED]"
```

## 6. Streamlit Upload Policy

- **No persistent uploads:** Streamlit does not persist user uploads by default.
- **Visualization only:** Temporary upload for visualization only.
- **Warning displayed:** "Do not upload patient-identifiable or clinical data."
- **No diagnostic claim:** Uploaded files never receive a diagnostic claim.
- **Privacy scan:** All uploads are privacy-scanned before processing.

## 7. Logging

- **No PHI in logs:** Logs never contain PHI.
- **No secrets in logs:** Logs never contain secrets.
- **Redaction:** Detected PHI/secrets are redacted before logging.

## 8. Incident Response

If PHI is detected:
1. **Stop:** Halt processing immediately.
2. **Quarantine:** Move file to `data/quarantine/`.
3. **Log:** Record detection (without PHI value).
4. **Notify:** Notify Data Governance Officer.
5. **Investigate:** Determine source of PHI.
6. **Remediate:** Fix source to prevent recurrence.
7. **Re-validate:** Full privacy scan after remediation.

## 9. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Privacy scan | Per dataset | Cybersecurity Officer |
| De-identification audit | Per release | Cybersecurity Officer |
| Privacy plan review | Monthly | Cybersecurity Officer |
