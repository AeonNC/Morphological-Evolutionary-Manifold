# Layer 09 — Simulated rare-cell screening benchmark: pre-registered plan

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting. This is **simulated MRD-style rare-cell screening**, not clinical MRD detection. "Target" means a cell-type label from MLL23; a high anomaly score is not a malignancy call.

Written 2026-11-14, before any Layer 09 result.

## Cell sets (MLL23, image-level split, no patient ids)
- Reference types (detector is fitted on these, train partition only): neutrophil_segmented, neutrophil_band, lymphocyte, monocyte, eosinophil, basophil.
- Target types, each evaluated separately against the reference types: myeloblast, promyelocyte_atypical, hairy_cell.
- All other classes are excluded from Layer 09.
- Independence: cell = image; reference and target pools are disjoint at image level only (no patient/slide information exists).

## Features
1. **Primary**: frozen ImageNet ResNet-50 embeddings (2048-d; linear-probe run). These are label-free, so the detector never saw a target label.
2. **Secondary, flagged optimistic**: EfficientNet-B0 classifier embeddings. That network was trained *with* the target classes as labels, so separation is partly supervised; results are not anomaly detection in the strict sense.
StandardScaler + PCA-50 fitted on train reference cells only.

## Detectors
Distance to centre, Mahalanobis (shrinkage), kNN-5 mean distance, IsolationForest (seed 42). Deep SVDD follows as a separate run with its own config.

## Thresholds and metrics (val only; test untouched until Layer 11)
- Val (reference + one target) split 50/50, hash-ordered and stratified (salt `rare-v1`): thresholds at FPR 1 % and 0.1 % chosen on the threshold half; everything reported on the assessment half.
- Cell level: AUROC, AUPRC (with chance level), TPR and achieved FPR at each operating point, false positives per 10,000 reference cells. An FPR is flagged unresolvable when the threshold half has < 1/FPR reference cells (≈1,400 reference cells per half, so 0.1 % is at the resolution limit).
- Bag level, model-based: N = 10,000 cells, prevalence 0, 10⁻⁴, 10⁻³, 10⁻²; alert when at least m cells are flagged, with m the smallest count giving P(alert | prevalence 0) ≤ 5 %. Computed under an independent-cell binomial model with the assessment-half TPR/FPR. Real specimens violate independence (slide/patient effects), so these are idealised numbers.

## Not done in this pass (stated)
Empirical bag resampling with top-k review yield, qualitative FP/FN inspection, score calibration, Deep SVDD, cross-dataset reference cells.

## Amendment 1 (2026-11-14 ~10:40 UTC, before the v2 run)
- **Deep SVDD added** as the fifth detector with a fixed configuration: bias-free MLP 50→128→128→128, Adam lr 1e-4, weight decay 1e-6, 150 epochs, batch 256, centre ε = 0.1, seed 42. It is fitted on train reference cells only. A collapsed encoder fails the run rather than being reported. Fixed before the run: `AnomalyDetector.fit` used to ignore `batch_size`.
- **Third feature set**: EfficientNet-B0 trained **without** the three target classes (`exclude_labels`; 18-way head kept, excluded cells never seen in training or model selection). This is the fair middle condition between label-free and target-supervised features.
- The v2 run (`runs/layer09_v2/`) reports all three feature sets and all five detectors. v1 results stay as reported.
