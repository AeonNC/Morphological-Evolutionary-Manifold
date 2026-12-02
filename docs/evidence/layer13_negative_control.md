# Layer 13A negative control — image statistics only (Research Use Only)

Protocol: `docs/DECISIONS.md` 2026-11-19 13:30 UTC (pre-registered before computing); exploratory follow-up 13:35 UTC.
Raw outputs: `MyDrive/MEM/runs/layer13_aml/negative_control/layer13_negative_control.json`, `layer13_negative_control_features.json`.
Data: the 13A cohort exactly, 92 patients (32 RUNX1::RUNX1T1, 60 control), 33,676 images after the same 1,032 overlap exclusions, 0 undecodable. No model and no MLL23 access.

## Pre-registered result
| Feature group (patient means) | Patient CV AUROC (5 seeds × 5 folds) | Seed-0 patient bootstrap 95 % CI | Label |
|---|---|---|---|
| **Acquisition** (border RGB mean/std, focus, image size) | **0.990 ± 0.003** | 0.968–0.999 | Fact |
| Colour (whole-image RGB, HSV histograms, grey percentiles) | 0.991 ± 0.002 | 0.974–1.000 | Fact |

**Pre-registered reading:** ≥ 0.90 → the 13A morphology interpretation is **weakened**.

## Exploratory follow-up (single features, patient level)
| Feature | AUROC (direction-free) | Control median | AML median |
|---|---|---|---|
| Image height/width | 0.50 | 144 | 144 (all 33,676 images are 144×144) |
| Focus (Laplacian variance) | 0.876 | 123.2 | 98.4 |
| Border blue mean | 0.811 | 226.3 | 233.1 |
| Border green std | 0.811 | 27.5 | 32.8 |
| Border green / red mean | 0.748 / 0.747 | 215.6 / 227.4 | 224.7 / 234.5 |
| Border red / blue std | 0.694 / 0.656 | 20.8 / 23.6 | 24.0 / 27.8 |

## Interpretation
- Image size is identical in both groups, so it is not a confound. *Fact.*
- Simple image statistics, with no classifier, separate the two cohorts about as well as MEM's suspicious-cell fraction (1.00). 13A therefore **does not show that the classifier's morphology calls add discriminative value** for this cohort. *Strong evidence.*
- The features are ambiguous. Focus on a 144 px cell-centred crop is dominated by the cell's own texture; blasts tend to have finer chromatin. A brighter, more variable border fits sparser red cells (for example anaemia) as well as a scanning or staining difference. The result is consistent with an acquisition artefact **or** with non-leukaemic blood differences between the cohorts, and does not establish either. *Inference.*
- Consequence: 13A is reported as "the cohorts are separable; the source of the separation is unresolved". The case-flag threshold derived from 13A is now even less supported. *Inference.*

## What would resolve it
Cases and controls acquired in the same batches/sessions (batch-matched), or a second laboratory; hard negatives (MDS, reactive states, other AML subtypes); a classifier-based analysis restricted to cell-interior pixels with background masked.
