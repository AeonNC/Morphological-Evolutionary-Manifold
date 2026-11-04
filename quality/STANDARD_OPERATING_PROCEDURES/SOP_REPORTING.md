# SOP: Reporting

## 1. Purpose
This SOP defines the procedure for generating research reports.

## 2. Scope
All reports must follow this procedure.

## 3. Procedure

### Step 1: Artifact Verification
1. Verify all artifact hashes.
2. Verify run provenance.
3. Verify locked-test status.
4. Verify no leakage.
5. Verify calibration status.
6. Verify claim linter status.
7. Verify citation registry.
8. Verify uncertainty intervals.
9. Verify degradation status.
10. If any check fails, produce only watermarked draft.

### Step 2: Claim Linting
1. Run claim linter on all text.
2. If prohibited claims found, **BLOCK**.
3. If claims have evidence-linked exception, **ALLOW**.

### Step 3: Report Generation
1. Include run manifest.
2. Include all metrics with CIs.
3. Include all limitations.
4. Include disclaimer.
5. Include provenance.

### Step 4: Report Verification
1. Verify report hash.
2. Verify all links valid.
3. Verify all figures have footers with disclaimer.
4. If any check fails, **BLOCK**.

## 4. Fail-Closed Rules
- If any artifact hash mismatch, **BLOCK**.
- If any prohibited claim, **BLOCK**.
- If no uncertainty intervals, **BLOCK**.
- If degraded run, produce only watermarked draft.
- No silent fallback.

## 5. Records
- Report JSON
- Claim lint report
- Artifact verification report
