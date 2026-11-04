# SOP: Calibration

## 1. Purpose
This SOP defines the procedure for calibrating classifiers.

## 2. Scope
All classifiers must be calibrated before final evaluation.

## 3. Procedure

### Step 1: Validation-Only Calibration
1. Fit temperature scaling on validation set only.
2. Never use test set for calibration.
3. Record calibration parameters.

### Step 2: Calibration Verification
1. Compute ECE on validation set.
2. Compute adaptive ECE on validation set.
3. Compute Brier score on validation set.
4. If ECE > 0.05, **WARN**.

### Step 3: Calibration Export
1. Export calibration parameters with model.
2. Record calibration provenance.
3. Verify calibration hash.

## 4. Fail-Closed Rules
- If calibration fit on test, **STOP**.
- If ECE > 0.05, **WARN** (do not block, but document).
- No uncalibrated export for final classifier results.
- No silent fallback.

## 5. Records
- Calibration parameters
- Calibration provenance
- ECE report
