# MEM Monitoring and Drift Plan

## 1. Purpose

This Monitoring and Drift Plan defines how MEM monitors model performance and detects drift over time.

## 2. Monitoring Scope

| Component | Metric | Frequency | Threshold |
|-----------|--------|-----------|-----------|
| Data quality | Image QC failure rate | Per batch | > 5% |
| Data quality | Label distribution shift | Per dataset | > 10% |
| Model performance | Calibration (ECE) | Per evaluation | > 0.05 |
| Model performance | AUPRC | Per evaluation | < 0.50 |
| Model performance | F1 | Per evaluation | < 0.70 |
| Topology | MCDS stability | Per experiment | CV > 0.3 |
| Anomaly | SVDD collapse | Per training | Variance < 1e-6 |
| System | Training time | Per run | > 24 hours |
| System | Memory usage | Per run | > 90% |

## 3. Drift Detection

### 3.1 Data Drift
- **Detection:** Compare feature distributions between training and new data.
- **Method:** KS test, PSI (Population Stability Index).
- **Threshold:** PSI > 0.2 indicates significant drift.

### 3.2 Concept Drift
- **Detection:** Monitor model confidence distribution.
- **Method:** Track mean confidence over time.
- **Threshold:** > 10% decrease in mean confidence.

### 3.3 Label Drift
- **Detection:** Compare label distributions.
- **Method:** Chi-square test.
- **Threshold:** p < 0.01.

## 4. Monitoring Procedures

### 4.1 Pre-Training
1. Verify data quality metrics.
2. Verify label distribution.
3. Verify no drift from expected.

### 4.2 During Training
1. Monitor loss curves.
2. Monitor gradient norms.
3. Monitor validation metrics.
4. Detect collapse early.

### 4.3 Post-Training
1. Run full evaluation suite.
2. Run robustness suite.
3. Run calibration audit.
4. Run claim linter.

### 4.4 Post-Deployment
1. Monitor input distribution.
2. Monitor output distribution.
3. Monitor abstention rate.
4. Monitor user feedback.

## 5. Drift Response

| Drift Level | Response |
|-------------|----------|
| **Low** | Document + monitor |
| **Medium** | Investigate + re-validate |
| **High** | Retrain + re-validate |
| **Critical** | Block + investigate + retrain |

## 6. Reporting

| Report | Frequency | Audience |
|--------|-----------|----------|
| Monitoring dashboard | Continuous | MLOps |
| Drift report | Monthly | QA Lead |
| Performance report | Per experiment | PI |
| Incident report | As needed | All |

## 7. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Monitoring plan | Monthly | MLOps Engineer |
| Drift analysis | Monthly | Biostatistician |
| Model performance | Per experiment | Medical-AI Architect |
