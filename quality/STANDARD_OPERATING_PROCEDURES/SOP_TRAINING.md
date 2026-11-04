# SOP: Training

## 1. Purpose
This SOP defines the procedure for safe and reproducible model training.

## 2. Scope
All model training must follow this procedure.

## 3. Procedure

### Step 1: Pre-Training Validation
1. Verify SplitLock is valid.
2. Verify all required labels are present.
3. Verify validation split exists.
4. Verify provenance is approved.
5. If any check fails, **STOP**.

### Step 2: Configuration
1. Load resolved immutable config.
2. Record all hyperparameters.
3. Record seed.
4. Record package versions.

### Step 3: Training
1. Use AdamW optimizer.
2. Use warmup + cosine schedule.
3. Use AMP with overflow detection.
4. Use gradient clipping.
5. Check for NaN/Inf loss.
6. Check for exploding gradients.
7. Save checkpoint with hash after each epoch.
8. Use early stopping on validation only.

### Step 4: Post-Training Validation
1. Verify checkpoint hash.
2. Verify no NaN/Inf in final model.
3. Verify validation metrics are valid.
4. If any check fails, **STOP**.

### Step 5: Calibration
1. Apply temperature scaling on validation only.
2. Record calibration parameters.
3. Verify ECE ≤ 0.05.
4. If ECE > 0.05, **WARN**.

## 4. Fail-Closed Rules
- If any pre-training check fails, training **does not start**.
- If NaN/Inf detected, training **stops**.
- If checkpoint hash mismatch, training **stops**.
- No training without valid SplitLock.
- No silent fallback.

## 5. Records
- Run manifest
- Training log
- Checkpoint hash
- Validation metrics
- Calibration parameters
