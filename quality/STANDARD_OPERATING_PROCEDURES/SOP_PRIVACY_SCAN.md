# SOP: Privacy Scan

## 1. Purpose
This SOP defines the procedure for scanning data for PHI.

## 2. Scope
All data must be privacy-scanned before entering any MEM workflow.

## 3. Procedure

### Step 1: Filename Scan
1. Scan all filenames for PHI patterns.
2. If PHI detected, **QUARANTINE**.

### Step 2: Metadata Scan
1. Scan all metadata fields for PHI patterns.
2. If PHI detected, **QUARANTINE**.

### Step 3: EXIF Scan
1. Scan all EXIF data for PHI patterns.
2. If PHI detected, **QUARANTINE**.

### Step 4: Content Scan
1. Scan all text content for PHI patterns.
2. If PHI detected, **QUARANTINE**.

### Step 5: Report
1. Generate privacy scan report.
2. Record all detections.
3. Record all redactions.

## 4. Fail-Closed Rules
- If PHI is detected, the file is **quarantined**.
- No PHI-containing file enters training/evaluation.
- No silent fallback.

## 5. Records
- Privacy scan report
- Quarantine log
- Redaction log
