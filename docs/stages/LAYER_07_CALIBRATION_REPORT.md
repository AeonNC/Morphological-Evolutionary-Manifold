# Layer 07 — Calibration of Layer 05 classifiers (MLL23, val)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting. A calibrated confidence is a statement about this model on this val set, not a clinical probability.

## Protocol
- Input: val logits dumped from each run's best checkpoint (`scripts/dump_val_logits.py`, commit `dc6b448`); the dump reproduced each run's reported val accuracy exactly (0 differing predictions).
- `calibration_protocol.run_calibration` (commit `cf7c503`, tests passed in Colab): every record id checked against the lock's val membership; val split by a hash-ordered, class-stratified rule (salt `calib-v1`) into a fit half and an assessment half; single temperature fitted on the fit half (LBFGS on log T, float64); metrics on the assessment half before and after.
- Runner: `scripts/run_calibration.py` (commit `efbdc96`), outputs in `MyDrive/MEM/runs/layer07/<run>/calibration.json`.
- Caveat: val was also used for checkpoint selection (early stopping). The assessment half is held out from the temperature fit only, not from model selection.

## Results (assessment half of val)

| Run | T | ECE (15-bin, top-label) before → after | NLL before → after |
|---|---|---|---|
| `mll23_resnet50_s42` | 1.302 | 0.0261 → 0.0100 | 0.2370 → 0.2225 |
| `mll23_efficientnet_b0_s42` | 1.230 | 0.0187 → 0.0080 | 0.1813 → 0.1745 |
| `mll23_vit_small_s42` | 1.245 | 0.0253 → 0.0086 | 0.2313 → 0.2215 |
| `mll23_vit_small_gla_s42` | 1.302 | 0.0286 → 0.0136 | 0.2116 → 0.1935 |
| `mll23_vit_small_gla_supcon_s42` | 1.262 | 0.023 → 0.0082 | 0.1841 → 0.1734 |
| `mll23_efficientnet_b0_s43` (seed) | 1.320 | 0.026 → 0.0151 | 0.2028 → 0.1854 |

## Reading
- All three models are mildly **over-confident** (T > 1 softens the probabilities). Temperature scaling more than halves ECE on held-out val images for each.
- Accuracy is unchanged by construction (temperature scaling does not change the argmax).
- Global ECE is dominated by the frequent classes; the rare and maturation-stage classes, where errors concentrate, are not separately calibrated here. No CIs yet.

## Not done yet
Per-class/classwise ECE, bootstrap CIs over images, cross-dataset calibration (needs a second partition-isolated dataset).

Note: the SupCon row comes from a CPU (fp32) dump made 2026-11-15; the CPU dump route was checked first by reproducing EfficientNet-B0 s42 val accuracy exactly (0 differing predictions). Values printed by `run_calibration.py` at 2–4 significant digits.
