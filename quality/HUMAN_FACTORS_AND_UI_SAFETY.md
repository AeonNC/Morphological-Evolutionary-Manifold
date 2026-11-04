# MEM Human Factors and UI Safety

## 1. Purpose

This Human Factors and UI Safety plan defines how MEM ensures safe and effective human-computer interaction in its research demonstration interface.

## 2. Principles

1. **No automation bias:** Users must not over-rely on system output.
2. **Clear scope:** Research-only purpose is always visible.
3. **Uncertainty display:** All scores show uncertainty.
4. **Abstention visibility:** Abstention reasons are always shown.
5. **No diagnostic claims:** UI never produces diagnostic language.

## 3. UI Safety Requirements

### 3.1 Disclaimer
- **Location:** Header and footer of every page.
- **Text:** "Research Use Only. MEM is a computational research framework and is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or minimal/measurable residual disease reporting."
- **Visibility:** Always visible, not dismissible.

### 3.2 Score Display
- **Uncertainty:** Every score shows confidence interval.
- **Input quality:** Every score shows input quality status.
- **OOD status:** Every score shows out-of-distribution status.
- **Provenance:** Every score shows source/provenance.

### 3.3 Abstention Display
- **Reason:** Abstention reason is always shown.
- **No score:** No score is shown when abstaining.
- **Guidance:** User is guided to provide better input.

### 3.4 Upload Safety
- **Warning:** "Do not upload patient-identifiable or clinical data."
- **No persistence:** Uploads are not persisted by default.
- **No diagnostic claim:** Uploaded files never receive diagnostic claims.

### 3.5 Error Display
- **Clear message:** Errors are displayed in plain language.
- **No raw stack traces:** Users do not see raw error details.
- **Guidance:** User is guided on how to resolve.

## 4. Human Factors Risks

| Risk | Mitigation |
|------|------------|
| Automation bias | Disclaimer, uncertainty display, research-only labeling |
| Misinterpretation | Clear scope, claim linter, no diagnostic language |
| Overconfidence | Uncertainty display, abstention, calibration |
| Unsafe upload | Warning, no persistence, privacy scan |
| Error confusion | Clear error messages, guidance |

## 5. UI Testing

| Test | Description |
|------|-------------|
| Disclaimer visibility | Verify disclaimer is always visible |
| Score uncertainty | Verify all scores show uncertainty |
| Abstention display | Verify abstention reason is shown |
| Upload warning | Verify upload warning is shown |
| Error clarity | Verify errors are clear and actionable |

## 6. Accessibility

- **Color contrast:** WCAG 2.1 AA compliant.
- **Keyboard navigation:** All features keyboard accessible.
- **Screen reader:** All text screen reader accessible.

## 7. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| UI safety review | Per release | HCI Lead |
| Human factors review | Per release | HCI Lead |
| Accessibility review | Per release | HCI Lead |
