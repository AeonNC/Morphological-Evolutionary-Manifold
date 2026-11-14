# Layer 09 — Simulated rare-cell screening benchmark: results (val only)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting. Simulated MRD-style rare-cell screening on MLL23 val cells; "target" is a cell-type label, not a malignancy call. This is not clinical MRD detection.

Protocol: `docs/stages/LAYER_09_PLAN.md` (written before results). Code `5dd528f`; output `MyDrive/MEM/runs/layer09/rare_cell_benchmark.json` (sha256 prefix `4bd34a261ce4`); summary via `scripts/summarize_layer09.py` (`8d6ec6f`). Test partition not accessed. Independence: image level (no patient ids). Single run, no CIs.

## 1. Cell-level discrimination (assessment half of val)
Best detector per cell (AUROC / AUPRC; AUPRC chance level in brackets).

| Target vs reference | Frozen ImageNet ResNet-50 (label-free) | EfficientNet-B0 embeddings (trained with target labels) |
|---|---|---|
| myeloblast [0.312] | 0.662 / 0.457 (kNN-5) | 0.990 / 0.987 (kNN-5) |
| promyelocyte_atypical [0.096] | 0.603 / 0.125 (Mahalanobis) | 0.9995 / 0.996 (kNN-5) |
| hairy_cell [0.147] | 0.637 / 0.227 (IsolationForest) | 0.998 / 0.990 (Mahalanobis) |

Distance-to-centre is the weakest detector everywhere (supervised features: AUROC 0.83–0.93).

## 2. Operating points (threshold chosen on the threshold half, assessed on the other half)
- Label-free features: at a 1 % FPR threshold, TPR is 0.007–0.033 for every target and detector. Effectively no screening ability.
- Supervised features, kNN-5 / Mahalanobis: TPR 0.94–0.99 at 1 % target FPR, but the **assessed FPR was 0.0140**, not 0.0100. At a 0.1 % target FPR, assessed FPR was 0.0000 with TPR 0.58–0.75. IsolationForest at the 0.1 % target gave assessed FPR 0.0056.

## 3. Bag-level model (N = 10,000 cells, independent-cell binomial; alert rule m set so P(alert | prevalence 0) ≤ 5 % at the threshold-half FPR)
- With the 1 % operating point, m = 116 flagged cells. The assessed FPR of 1.4 % predicts about 140 false flags per 10,000 reference cells, so **P(false alert at prevalence 0) = 0.985** for every supervised kNN-5/Mahalanobis/IsolationForest row. The rule fails on held-out cells.
- With the 0.1 % operating point (m = 13), supervised kNN-5/Mahalanobis gave P(alert) = 0.000 at prevalences 0, 10⁻⁴ and 10⁻³, and 1.000 at 10⁻². With 10,000 cells and TPR ≈ 0.6–0.75, 10⁻³ prevalence gives about 7 expected flagged targets, below m = 13.
- No configuration separated prevalence 10⁻³ or 10⁻⁴ from prevalence 0 under this model.

## 4. Reading
1. **Frozen generic features are not enough** to find these target cell types as anomalies (AUROC 0.57–0.66). This is a negative result for label-free anomaly detection here.
2. **Near-perfect separation with supervised embeddings is expected and optimistic.** The network was trained to tell these exact classes apart (on train images; val held out). That is supervised classification by another route, not discovery of unknown abnormal cells.
3. **Bag-level screening is limited by how precisely the false-positive rate is known.** About 1,400–2,000 reference cells per val half give an FPR estimate with a standard error of roughly 0.0025 at 1 % (about 25 % relative). Over 10,000 cells that shift moves the expected false flags past the alert threshold. Reliable low-prevalence screening needs far more reference cells to set thresholds and a more conservative rule, and under independence it still could not reach 10⁻³ with N = 10,000.
4. Real specimens add slide and patient correlation, which this model ignores. The numbers above are best cases.

## 4b. Deep SVDD (Amendment 1 config; run `425ab0e`, 2026-11-14, same val halves)
Bias-free MLP 50→128→128→128, 150 epochs, batch 256, lr 1e-4, centre ε 0.1, seed 42. No collapse: embedding std 0.014 (label-free) and 0.0055 (supervised), against a 1e-4 threshold. Training loss fell from 5.44 to 0.036 and from 1.43 to 0.0046.

| Target | Label-free AUROC / AUPRC | Target-supervised AUROC / AUPRC |
|---|---|---|
| myeloblast | 0.573 / 0.389 | 0.917 / 0.877 |
| promyelocyte_atypical | 0.536 / 0.115 | 0.995 / 0.990 |
| hairy_cell | 0.556 / 0.208 | 0.963 / 0.898 |

- Deep SVDD is **below** the simple baselines on both feature sets (label-free best 0.60–0.66; supervised kNN-5 0.990–0.9995).
- On supervised features its 1 % threshold held better on held-out cells (assessed FPR 0.0077, against 0.0140 for kNN-5/Mahalanobis). Its bag rule therefore gave P(false alert) = 0.000 at prevalence 0 and P(alert) = 0.94–1.00 at 10⁻², with nothing at 10⁻³.
- Reading: a learned one-class boundary did not beat nearest-neighbour distances here. Its advantage was a more stable FPR estimate, not better ranking.

## 5. Not done
Target-excluded features (v2 run queued); empirical bag resampling with top-k review yield; qualitative FP/FN review; a target-excluded supervised feature extractor (train a classifier without target classes, then detect targets as anomalies), which is the fair middle condition between §1's two columns; CIs.
