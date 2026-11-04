# SOP: Anomaly Detection

## 1. Purpose
This SOP defines the procedure for rare-cell anomaly detection experiments.

## 2. Scope
All anomaly detection experiments must follow this procedure.

## 3. Procedure

### Step 1: Mixture Creation
1. Create mixtures after split locking.
2. No record/cell/patient/source reuse across splits.
3. Retain every component record ID.
4. Verify prevalence.
5. Retain source composition.
6. Retain random seed.

### Step 2: Deep SVDD Training
1. Declare normal/reference class explicitly.
2. Train center on normal training data only.
3. Check for contamination.
4. Detect representation collapse.
5. Apply variance floor.

### Step 3: Threshold Selection
1. Select threshold on validation only.
2. Lock threshold before test.
3. Record threshold provenance.
4. Never use test labels for threshold.

### Step 4: Evaluation
1. Compute AUPRC (primary).
2. Compute AUROC.
3. Compute sensitivity at FPR 10%, 5%, 1%, 0.1%.
4. Compute false positives per 1000 normal cells.
5. Compute bag-level detection probability.
6. Compute bootstrap CIs.

## 4. Fail-Closed Rules
- If mixture reuse detected, **STOP**.
- If threshold fit on test, **STOP**.
- If SVDD collapse detected, **STOP**.
- If normal class not declared, **STOP**.
- No clinical MRD claims.
- No silent fallback.

## 5. Records
- Mixture composition
- Threshold provenance
- Evaluation metrics
- Collapse detection report
