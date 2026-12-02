# Conference audit E2/E3 — results (13A cohort, MLL-Helmholtz / AML_Hehr)

Research Use Only. Pre-registered: docs/DECISIONS.md 2026-11-21 06:50 UTC. Script `scripts/conf_e2e3_audit.py`.

Patients 92 (AML 32, control 60); images 33676; overlap-excluded 1032; undecodable 0. Created 2026-11-21T07:49:41.385676+00:00.

Patient-level CV AUROC (logistic regression, stratified 5-fold, seeds 0-4; 95 % CI = patient bootstrap, seed 0).

| Condition | Feature group | AUROC mean ± SD | 95 % CI | Images used | Pre-registered reading |
|---|---|---|---|---|---|
| raw | acquisition | 0.990 ± 0.003 | 0.968–0.999 | 33676 | separates the groups (>= 0.90) |
| raw | colour | 0.991 ± 0.002 | 0.974–1.000 | 33676 | separates the groups (>= 0.90) |
| raw | interior | 0.969 ± 0.007 | 0.911–0.989 | 33614 | separates the groups (>= 0.90) |
| raw | background | 0.938 ± 0.026 | 0.857–0.969 | 33614 | separates the groups (>= 0.90) |
| reinhard | acquisition | 0.995 ± 0.001 | 0.981–1.000 | 33676 | separates the groups (>= 0.90) |
| reinhard | colour | 0.999 ± 0.001 | 0.991–1.000 | 33676 | separates the groups (>= 0.90) |
| reinhard | interior | 0.997 ± 0.004 | 0.997–1.000 | 33630 | separates the groups (>= 0.90) |
| reinhard | background | 1.000 ± 0.000 | 1.000–1.000 | 33630 | separates the groups (>= 0.90) |
| macenko | acquisition | 0.985 ± 0.003 | 0.968–1.000 | 33676 | separates the groups (>= 0.90) |
| macenko | colour | 0.997 ± 0.001 | 0.984–1.000 | 33676 | separates the groups (>= 0.90) |
| macenko | interior | 0.989 ± 0.007 | 0.980–1.000 | 33585 | separates the groups (>= 0.90) |
| macenko | background | 0.984 ± 0.003 | 0.961–0.999 | 33585 | separates the groups (>= 0.90) |

Per-condition counts (images where normalisation fell back to the raw image / where the cell mask failed):

- raw: normalisation fallback 0, mask failed 62
- reinhard: normalisation fallback 0, mask failed 46
- macenko: normalisation fallback 3, mask failed 91

Stain reference: runs/layer06_stain/stain_*.json (MLL23 train, n=500, seed 42). No reference fitted on this cohort.

## Reading against the pre-registered rules

- **Check:** the raw acquisition group reproduces E1 exactly (0.990 ± 0.003, CI 0.968–0.999), so the pipeline matches the earlier result.
- **E2 (masked statistics):** both groups separate the cohorts: interior 0.969 ± 0.007 and background 0.938 ± 0.026. The pre-registered "signal mainly outside the cell" pattern (background ≥ 0.90 with interior ≤ 0.70) was **not** observed.
  - Background-only statistics, which exclude the central cell, still separate AML from controls (≥ 0.90). This is consistent with acquisition differences **or** with non-leukaemic blood differences such as red-cell density; this design cannot tell them apart.
  - Interior separation is expected if the central cells differ morphologically (blasts vs normal leukocytes). It does not show by itself that the separation is morphology rather than staining or acquisition.
- **E3 (stain normalisation):** neither Reinhard nor Macenko removes the separability. Every group stays ≥ 0.98, and Reinhard raises it slightly. Pre-registered reading: **normalisation does not remove the separability.** Caveat (pre-registered limitation): per-image Reinhard/Macenko use whole-image statistics, so content from the central cell can propagate into the background pixels after normalisation. The rise to 1.000 for the Reinhard background group should therefore not be read as a stronger background effect.
- **Overall (evidence strength: strong for the measurements, inference for the cause):** on this public AML-vs-control benchmark, simple non-learned image statistics separate the cohorts almost perfectly. This holds with or without the central cell, and after two standard stain normalisations. Near-perfect classifier separation on this benchmark is therefore not, by itself, evidence that a model has learned leukaemic morphology. The source (acquisition vs non-leukaemic blood differences) remains unresolved; a cohort with matched acquisition and disease controls is needed to separate the two.
- Mask failures: raw 62, Reinhard 46, Macenko 91 images (≤ 0.3 %), excluded from the E2 groups only. Macenko fell back to the raw image for 3 images.

## Post-hoc mask check (2026-11-21, after results; does not change any number)
- `scripts/conf_mask_figure.py` (b15a5eb), seed 2026: 6 random example cells (3 AML, 3 control patients) under raw/Reinhard/Macenko, plus a QC sheet of 40 random raw images. Outputs on Drive `runs/conf_e2e3/figures/` (images not committed: no image redistribution).
- Visual reading by the AI assistant (needs confirmation by a person): the Otsu-saturation mask mostly follows the densely stained **nucleus**, not the whole cell. For leukocytes with visible cytoplasm (neutrophils, lymphocytes), much of the cytoplasm falls in the "background" group. 2/40 masks outlined red cells or a neighbouring cell. After Macenko, red cells turn more purple and the mask sometimes leaks into them. 0/40 rule-based failures.
- **Consequence:** "interior" = nucleus-dominated; "background" = plasma + red cells + part of the leukocyte cytoplasm. The background AUROC (0.938) cannot be attributed to non-cellular content alone; E2 does not localise the signal cleanly. The E1 and E3 readings are unchanged. Paper wording corrected accordingly.
