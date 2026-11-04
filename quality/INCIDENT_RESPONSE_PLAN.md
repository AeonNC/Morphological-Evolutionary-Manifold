# MEM Incident Response Plan

## 1. Purpose

This Incident Response Plan defines how MEM handles safety, security, and quality incidents. It ensures rapid, coordinated response to any incident.

## 2. Incident Classification

| Severity | Description | Response Time | Escalation |
|----------|-------------|---------------|------------|
| **Critical** | Patient harm, data breach, safety failure | Immediate | PI + Management |
| **High** | Invalid results, leakage, privacy exposure | 1 hour | QA Lead + Safety Officer |
| **Medium** | Test failure, calibration failure, claim violation | 4 hours | QA Lead |
| **Low** | Documentation, minor bug, performance | 24 hours | Assigned engineer |

## 3. Incident Response Process

### 3.1 Detection
- Automated monitoring (tests, scans, linters)
- Manual review
- User report

### 3.2 Triage
1. Classify severity.
2. Assess impact.
3. Identify affected artifacts.
4. Assign owner.

### 3.3 Containment
1. Stop affected process.
2. Quarantine affected data/artifacts.
3. Block downstream artifacts.
4. Preserve evidence.

### 3.4 Investigation
1. Identify root cause.
2. Assess scope.
3. Document findings.
4. Identify corrective actions.

### 3.5 Remediation
1. Implement fix.
2. Re-run affected tests.
3. Re-run quality gates.
4. Update documentation.
5. Update traceability.

### 3.6 Recovery
1. Unquarantine if appropriate.
2. Re-generate affected artifacts.
3. Verify all gates pass.
4. Resume normal operation.

### 3.7 Post-Incident
1. Document incident.
2. Identify lessons learned.
3. Update procedures.
4. Update risk register.
5. Schedule follow-up.

## 4. Incident Types

### 4.1 Data Breach
- **Trigger:** PHI detected in approved data
- **Response:** Quarantine + investigate source + remediate + re-scan
- **Escalation:** Critical

### 4.2 Leakage
- **Trigger:** Protected-group overlap detected
- **Response:** Stop + new split + lock + re-run
- **Escalation:** High

### 4.3 Claim Violation
- **Trigger:** Prohibited claim in output
- **Response:** Block report + correct + re-lint
- **Escalation:** High

### 4.4 Calibration Failure
- **Trigger:** ECE > threshold
- **Response:** Recalibrate + re-evaluate
- **Escalation:** Medium

### 4.5 Model Collapse
- **Trigger:** SVDD collapse detected
- **Response:** Adjust hyperparameters + retrain
- **Escalation:** Medium

### 4.6 Dependency Vulnerability
- **Trigger:** Vulnerability scan failure
- **Response:** Update dependency + re-test
- **Escalation:** High

### 4.7 Secret Exposure
- **Trigger:** Secret detected in repository
- **Response:** Remove + rotate + scan
- **Escalation:** Critical

## 5. Communication

| Audience | Timing | Channel |
|----------|--------|---------|
| Internal team | Immediate | Slack/Email |
| Management | Within 1 hour | Email |
| Stakeholders | Within 24 hours | Email |
| Public | As needed | Website |

## 6. Post-Incident Review

Within 1 week of incident resolution:
1. What happened?
2. Why did it happen?
3. How was it detected?
4. How was it resolved?
5. How can we prevent recurrence?
6. What did we learn?

## 7. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Incident response plan | Monthly | Clinical Safety Officer |
| Incident response drill | Quarterly | Quality Assurance Lead |
