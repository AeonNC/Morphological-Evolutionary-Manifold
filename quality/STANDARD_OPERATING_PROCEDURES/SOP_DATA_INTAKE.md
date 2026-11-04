# SOP: Data Intake

## 1. Purpose
This SOP defines the procedure for acquiring and validating new datasets for MEM.

## 2. Scope
All new datasets must follow this procedure before entering any MEM workflow.

## 3. Procedure

### Step 1: Source Verification
1. Identify official source URL.
2. Verify URL is accessible and official.
3. Record source URL in SOURCE_METADATA.
4. If source cannot be verified, **STOP**.

### Step 2: License Verification
1. Identify license from official documentation.
2. Record license in SOURCE_METADATA.
3. If license is unknown, **STOP**.
4. If license does not permit research use, **STOP**.

### Step 3: Download
1. Download from official source only.
2. Record download date and method.
3. Never use unknown-provenance mirrors.

### Step 4: Integrity Verification
1. Compute SHA256 hash of all files.
2. Record hashes in SOURCE_METADATA.
3. If hashes do not match expected, **STOP**.

### Step 5: Schema Validation
1. Validate file structure against expected schema.
2. Validate image/label mapping.
3. If schema does not match, **STOP**.

### Step 6: Privacy Scan
1. Run privacy scanner on all files.
2. Scan filenames, metadata, EXIF.
3. If PHI detected, **QUARANTINE**.

### Step 7: Approval
1. Submit SOURCE_METADATA for review.
2. Data Governance Officer approves or rejects.
3. If rejected, **STOP**.

## 4. Fail-Closed Rules
- If any step fails, the dataset is **quarantined**.
- No dataset enters training/evaluation without approval.
- No silent fallback to unverified data.

## 5. Records
- SOURCE_METADATA.json
- Download log
- Integrity report
- Privacy scan report
- Approval record
