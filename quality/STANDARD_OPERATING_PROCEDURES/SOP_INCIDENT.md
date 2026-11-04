# SOP: Incident Response

## 1. Purpose
This SOP defines the procedure for responding to safety, security, and quality incidents.

## 2. Scope
All incidents must follow this procedure.

## 3. Procedure

### Step 1: Detection
1. Identify incident.
2. Classify severity.
3. Assess impact.

### Step 2: Containment
1. Stop affected process.
2. Quarantine affected data/artifacts.
3. Block downstream artifacts.
4. Preserve evidence.

### Step 3: Investigation
1. Identify root cause.
2. Assess scope.
3. Document findings.

### Step 4: Remediation
1. Implement fix.
2. Re-run affected tests.
3. Re-run quality gates.
4. Update documentation.

### Step 5: Recovery
1. Unquarantine if appropriate.
2. Re-generate affected artifacts.
3. Verify all gates pass.
4. Resume normal operation.

### Step 6: Post-Incident
1. Document incident.
2. Identify lessons learned.
3. Update procedures.
4. Update risk register.

## 4. Fail-Closed Rules
- If incident detected, affected process **stops**.
- If incident not resolved, process **remains stopped**.
- No silent fallback.
- No suppression of failure.

## 5. Records
- Incident report
- Investigation findings
- Remediation actions
- Lessons learned
