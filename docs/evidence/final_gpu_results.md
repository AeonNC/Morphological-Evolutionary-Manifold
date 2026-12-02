# Task 4 (HED-light augmentation-only arm) and Layer 14 (C-NMC leakage study) — results

Research Use Only. Pre-registered DECISIONS 2026-11-27 (re-run after the incidents of DECISIONS 2026-11-29). Colab T4, 2026-12-02, single queue at `8ddf2c8`. Validation only; no test partition of any dataset read. Raw values: `final_gpu/final_gpu_summary_val.json`.

## Task 4 — augmentation-only arm (MLL23, EfficientNet-B0, val balanced accuracy)
| Seed | Raw | HED-light | Difference |
|---|---|---|---|
| 42 | 0.856 | 0.864 | +0.008 |
| 43 | 0.855 | 0.840 | −0.015 |
| 44 | 0.828 | 0.850 | +0.022 |
| mean ± SD | 0.846 ± 0.016 | 0.851 ± 0.012 | |

**Pre-registered reading:** all three same-seed differences lie inside the raw seed range (0.028) and change sign → **no detectable effect** of HED-light colour augmentation. Together with the stain ablation: on this single-laboratory dataset neither normalisation (Reinhard, Macenko) nor colour augmentation changes validation performance detectably. Cross-site value untested. HED vectors are an H&E basis applied to MGG-stained cells (stated limitation).

## Layer 14 — patient-grouped vs cell-random 5-fold CV (C-NMC fold_0+fold_1, EfficientNet-B0, s42)
| Fold | Grouped (patient-disjoint) | Leaky (cell-random) |
|---|---|---|
| 0 | 0.886 | 0.936 |
| 1 | 0.749 | 0.964 |
| 2 | 0.917 | 0.931 |
| 3 | 0.919 | 0.942 |
| 4 | 0.582 | 0.939 |
| mean ± SD | **0.811 ± 0.145** | **0.942 ± 0.013** |

- Leaky val folds share every patient with training (41–42 of 41–42); grouped folds share none.
- **Pre-registered reading:** inflation = 0.942 − 0.811 = **+0.132**. The threshold was 2 × grouped SD = 0.291, so by the pre-registered rule **leakage inflation is "not detected at this size"**. This is reported as the primary result.
- **Exploratory (not pre-registered, stated as such):** the rule was dominated by between-fold variation in the grouped arm (fold 4: 0.582; fold 1: 0.749), which the leaky arm does not show (SD 0.013, about 11× smaller). Leaky exceeded grouped in every fold (by 0.014 to 0.356), but folds are not paired units, so no test is claimed. The qualitative pattern — a higher and much less variable estimate when patients leak — matches the expected direction; with 5 folds of about 8 patients the study is under-powered for the chosen rule.
- Fold 4's grouped score (0.582) is unexplained; a per-patient breakdown (CPU, from saved outputs) would be exploratory and is not yet done.
- Limitations: one dataset of pre-segmented cells, one backbone, one seed per fold; measures estimate inflation, not cross-site generalisation.
