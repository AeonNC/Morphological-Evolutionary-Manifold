# Layer 13 — patient-level validation: results (Research Use Only)

Protocol: `docs/DECISIONS.md` 2026-11-17 19:00 UTC (pre-registered before data access). Follow-ups P1–P4: DECISIONS 2026-11-18 15:45 UTC (specified before computing; exploratory). Raw outputs (copied from Drive, SHA-256 in `layer13/SHA256SUMS`): `layer13/layer13_aml_patient_level.json`, `layer13/cnmc_*.json`, `layer13/layer13_posthoc.json` (script `scripts/layer13_posthoc.py`; it reproduces the 13A primary AUROC from the saved cell probabilities before computing anything else).

Evidence labels: **Fact** = read directly from a run artefact. **Inference** = our interpretation.

## 13A — AML (RUNX1::RUNX1T1) vs control, MLL-Helmholtz, patient level

| Item | Result | Label |
|---|---|---|
| Cohort | 92 patients (32 AML, 60 control); 34,708 images; 1,032 excluded by the MLL23 overlap audit → 33,676 | Fact |
| Overlap audit vs MLL23 | 0 exact-file, 0 decoded-pixel, 1,032 dHash ≤ 4; spread over 88/92 patients (max 45 per patient) | Fact |
| **Primary: AUROC of the suspicious-cell fraction** | **1.00** (perfect separation; the patient bootstrap CI [1.00, 1.00] is degenerate and not informative) | Fact |
| Separation margin | highest control fraction 0.061 (control/MKF) vs lowest AML fraction 0.067 (AML/VMO) | Fact |
| Blast fraction alone | AUROC 0.949 [0.889, 0.990] | Fact |
| Secondary: 18-class composition, logistic regression, patient-level CV | AUROC 1.00 in all 5 seeds | Fact |
| **Pre-registered app rule (any single suspicious cell)** | sensitivity 1.00 (32/32), **specificity 0.12 (7/60)**: refuted | Fact |
| P2 fraction flag, threshold chosen on training folds only | sensitivity 0.91 ± 0.03, specificity 1.00 ± 0.00 (5 seeds × 5 folds); fold thresholds 0.104–0.143 | Fact (exploratory) |
| P1 cells per patient needed | 10 cells: median AUROC 0.94 [0.89, 0.98]; 25: 0.99 [0.96, 1.00]; 50: 1.00 [0.98, 1.00]; 100: 1.00 [0.996, 1.00] | Fact (exploratory) |
| P3 which classes carry the signal | "atypical promyelocyte" alone 0.999; without it 0.921; myeloblast alone 0.949; hairy cell alone 0.41; neoplastic lymphocyte alone 0.50 | Fact (exploratory) |

Interpretation:
- At patient level, with a few hundred cells per patient, the fraction of cells the model calls leukaemia-associated separates this AML subtype from controls in this cohort. **Inference**, strong within this cohort; generality untested.
- The signal comes mostly from cells assigned to MLL23's "atypical promyelocyte" class. In MLL23 that class comes from APL (PML::RARA). The AML tested here is not APL, so the model responds to abnormal immature myeloid morphology, not to that literal cell type. The app now says so next to every finding (`LABEL_NOTE`). **Inference**.
- Perfect separation in 92 patients is not evidence of perfect performance in general. The margin between groups is narrow (0.061 vs 0.067).
- Independence: controls and AML come from the same dataset and laboratory, so a scanner or stain difference between the groups is unlikely to explain the result. The classifier was trained on MLL23 from the same laboratory. Images are disjoint from MLL23 after the audit, but shared patients cannot be ruled out. **This is not external validation.**

> **Negative control (2026-11-19):** image statistics alone (background, focus) separate the same 92 patients with patient CV AUROC 0.990 ± 0.003; see `layer13_negative_control.md`. The 13A separation therefore does not demonstrate added value of the classifier's morphology calls; its source (acquisition vs non-leukaemic blood differences) is unresolved.

## 13B — ALL vs normal, C-NMC 2019, patient-disjoint held-out fold

| Item | Result | Label |
|---|---|---|
| Split (lock `cnmc_patient_lock.json`) | train 34 / val 8 / test 31 patients (official fold 2 = test: 17 ALL, 14 normal; 3,459 cells); 188 cross-patient duplicate images excluded | Fact |
| Training | EfficientNet-B0, 224 px, AdamW 3e-4, early stopping on val loss; best epoch 2 of 7; val loss unstable (0.27–1.04) with only 8 val patients | Fact |
| **Primary: patient-level AUROC (mean cell probability)** | **0.954 [0.866, 1.00]** (patient bootstrap) | Fact |
| Cell level (test, once, access logged) | balanced accuracy 0.751 [0.736, 0.766]; ALL recall 0.97, normal (hem) recall 0.53 | Fact |
| P4 descriptive at the default 0.5 cut | sensitivity 17/17, specificity 6/14 (0.43); normal patients' mean P(ALL) ranges 0.18–0.91 | Fact (exploratory, not tuned) |
| Calibration | temperature from val (T = 0.80) made test calibration worse: ECE 0.049 → 0.067, NLL 0.446 → 0.487 | Fact |

Interpretation:
- Patients are ranked well, but the model is biased towards ALL. Normal cells are often called ALL, so no usable patient-level cut-off exists yet, and the val set (2 normal patients) is too small to choose one. **Inference**.
- Temperature scaling on 8 val patients does not transfer. Calibration needs patient-level held-out data. **Inference**.
- C-NMC images are pre-segmented cells on black backgrounds, not smear fields. This model is not part of the smear app.
- Erratum: `test_metrics.json` of this run says "test split of MLL23". That text was hard-coded and is wrong (fixed in code; DECISIONS 2026-11-18).

## What changed in the app (`src/mem/app/case_analysis.py`)
- The any-single-cell flag is replaced by a case-level fraction flag: `candidate_abnormal_cells` if ≥ 10.4 % of ≥ 25 analysed cells are suspicious suggestions. Fewer than 25 cells gives `insufficient_cells`; suspicious cells below the threshold give `isolated_findings`. Individual suspicious cells are always listed for review.
- The threshold and minimum cell count come from 13A (P2 rule on all 92 patients; P1). **They have not been validated on another cohort, AML subtype, laboratory or smear-field input.** The app states this in `FLAG_STATUS`.

## Not shown by Layer 13
Performance on other AML subtypes, on ALL in smear fields, on MDS or reactive states (the clinically hard negatives), across laboratories, or on cells from the app's own detector. No clinical claim follows.
