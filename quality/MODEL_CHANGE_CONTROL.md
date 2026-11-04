# MEM Model Change Control

## 1. Purpose

This Model Change Control plan defines how model changes are proposed, reviewed, approved, and implemented. It ensures that no model change bypasses validation.

## 2. Change Classification

| Class | Description | Approval Required |
|-------|-------------|-------------------|
| **Critical** | Architecture change, training data change, split change | PI + QA + Safety |
| **Major** | Hyperparameter change, new feature, new dataset | QA + Safety |
| **Minor** | Bug fix, documentation, config update | QA |
| **Patch** | Typo, comment, formatting | Self |

## 3. Change Request Process

### 3.1 Proposal
1. Create Change Request (CR) with:
   - CR ID
   - Reason for change
   - Description of change
   - Impact analysis
   - Affected artifacts
   - Proposed implementation

### 3.2 Review
1. Technical review by relevant engineer.
2. Safety review by Clinical Safety Officer.
3. Quality review by Quality Assurance Lead.
4. Final approval by Principal Investigator (for Critical/Major).

### 3.3 Implementation
1. Implement change in feature branch.
2. Run all affected tests.
3. Update traceability matrix.
4. Update control evidence matrix.
5. Document in run manifest.

### 3.4 Validation
1. Re-run all affected tests.
2. Re-run quality gates.
3. Verify no regression.
4. Update artifact hashes.

### 3.5 Approval
1. Merge to main branch.
2. Tag release.
3. Update model registry.

## 4. Model Registry

| Model ID | Version | Architecture | Training Data | Split Lock | Status | Approved By |
|----------|---------|--------------|---------------|------------|--------|-------------|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 5. Change Request Template

```yaml
change_request_id: CR-YYYY-NNN
date: YYYY-MM-DD
author: Name
title: Short description
reason: Why this change is needed
description: Detailed description
impact_analysis:
  affected_modules: [list]
  affected_tests: [list]
  affected_artifacts: [list]
  affected_gates: [list]
implementation:
  files_changed: [list]
  tests_added: [list]
  tests_modified: [list]
validation:
  tests_run: [list]
  gates_passed: [list]
  regression_check: PASS/FAIL
approval:
  technical_reviewer: Name
  safety_reviewer: Name
  quality_reviewer: Name
  pi_approval: Name (if Critical/Major)
status: DRAFT/UNDER_REVIEW/APPROVED/REJECTED/IMPLEMENTED
```

## 6. Emergency Changes

For emergency changes (e.g., critical bug fix):
1. Implement fix immediately.
2. Document in CR.
3. Run all tests.
4. Retroactive review within 24 hours.
5. Full validation within 48 hours.

## 7. Version Control

- All model changes are in feature branches.
- Main branch is protected.
- Releases are tagged.
- Model checkpoints are hashed.

## 8. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Change request review | Per CR | Quality Assurance Lead |
| Model registry audit | Monthly | Quality Assurance Lead |
| Change control review | Monthly | Quality Assurance Lead |
