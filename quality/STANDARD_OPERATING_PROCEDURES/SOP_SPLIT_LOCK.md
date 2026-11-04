# SOP: Split Lock

## 1. Purpose
This SOP defines the procedure for creating and managing split locks.

## 2. Scope
All experiments must use split locks to prevent leakage.

## 3. Procedure

### Step 1: Group Identification
1. Identify all protected groups (patient, subject, slide, parent image, duplicate cluster, near-duplicate cluster).
2. Record all group identifiers.

### Step 2: Group-Aware Split
1. Assign all records sharing a protected group to exactly one split.
2. Patient/subject/slide/source grouping takes precedence over class stratification.
3. Related ALL-IDB1/ALL-IDB2 records cannot cross train/val/test.

### Step 3: Split Verification
1. Verify no protected-group overlap across splits.
2. Verify no exact duplicate across splits.
3. Verify no near-duplicate across splits.
4. If any overlap detected, **STOP**.

### Step 4: Lock Creation
1. Create SplitLock with:
   - Manifest hash
   - Split hash
   - Dataset fingerprint hashes
   - Seed
   - Group identifiers
   - Timestamp
   - Lock status
2. Save SplitLock to `data/manifests/split_lock.json`.

### Step 5: Lock Verification
1. Verify SplitLock hash.
2. Verify no changes since lock creation.
3. If changes detected, **STOP**.

## 4. Fail-Closed Rules
- If any overlap detected, execution **stops**.
- If SplitLock is invalid, execution **stops**.
- No training/evaluation without valid SplitLock.
- No silent fallback.

## 5. Records
- SplitLock JSON
- Split audit report
- Group assignment log
