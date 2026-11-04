# MEM Fairness and Equity Plan

## 1. Purpose

This Fairness and Equity Plan defines how MEM evaluates and ensures fairness in its research outputs.

## 2. Scope

MEM uses public research datasets. Demographic metadata (age, sex, ethnicity) may not be available for all datasets. Fairness evaluation is performed only when validated metadata exists.

## 3. Fairness Principles

1. **Transparency:** Fairness limitations are documented.
2. **Subgroup evaluation:** Performance is evaluated across available subgroups.
3. **No demographic inference:** Demographics are never inferred from images.
4. **Claim limitation:** Claims are limited when fairness cannot be measured.

## 4. Available Subgroups

| Subgroup | Availability | Datasets |
|----------|-------------|----------|
| Source/site | Often available | All |
| Scanner/camera | Sometimes available | All |
| Stain type | Often available | All |
| Disease category | Available | AML, ALL, CML, CLL |
| Age | Rarely available | Varies |
| Sex | Rarely available | Varies |
| Ethnicity | Rarely available | Varies |

## 5. Fairness Metrics

| Metric | Description | Threshold |
|--------|-------------|-----------|
| Demographic parity | Equal positive rate across subgroups | Difference < 0.1 |
| Equalized odds | Equal TPR and FPR across subgroups | Difference < 0.1 |
| Calibration | Equal calibration across subgroups | ECE difference < 0.05 |

## 6. Fairness Evaluation Procedure

1. **Identify available subgroups** from metadata.
2. **Evaluate performance** for each subgroup.
3. **Compare metrics** across subgroups.
4. **Document disparities** if found.
5. **Limit claims** if fairness cannot be established.

## 7. Fairness Limitations

When demographic metadata is unavailable:
- State: "Fairness cannot be measured for this dataset."
- Do not infer demographics.
- Limit claims to available subgroups.
- Document as limitation.

## 8. Reporting

| Report | Content |
|--------|---------|
| Fairness report | Subgroup performance, disparities, limitations |
| Claim limitation | What claims are limited and why |

## 9. Review

| Review | Frequency | Owner |
|--------|-----------|-------|
| Fairness evaluation | Per experiment | Biostatistician |
| Fairness plan review | Monthly | Biostatistician |
