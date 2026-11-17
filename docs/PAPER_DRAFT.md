# DRAFT — MEM: leakage-controlled evaluation of morphology representations, population topology and simulated rare-cell screening on single-cell blood images

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
> Working draft generated from the repository's reports (`docs/stages/*`, `docs/RESULTS_SUMMARY.md`). Every number is copied from a run artefact; items marked **[PENDING]** are not yet available. Authors: Nikhil S A, Shreya Maiti; guide: Dr. T. Poongodi (order and affiliations to be confirmed by the team).

## Abstract (to be finalised after Layer 11)
We present MEM, a research framework for single-cell peripheral-blood morphology that treats leakage prevention as a primary experimental control. On MLL23 (18 cell-type classes, 41,621 images; image-level split because no patient identifiers are released), fine-tuned CNN and ViT backbones reach validation balanced accuracy 0.79–0.86. Global-local attention adds +0.056 [0.036, 0.082] to a ViT-S baseline. Frozen ImageNet features reach 0.65. Persistent-homology descriptors of synthetic cell populations are dominated by cell count and add little beyond classify-then-count. Label-free anomaly detection does not find rare target cell types (AUROC ≤ 0.66), and bag-level screening is limited by the precision of false-positive-rate estimates. Locked-test results: **[PENDING]**.

## 1. Data and partitioning
- **MLL23** (Shetab Boushehri et al., *Sci Data* 2025; Zenodo 10.5281/zenodo.14277609 v1, CC BY 4.0). All 18 archives were verified against the record's MD5 sums (18/18), and 41,621 images were hashed with 0 decode errors.
- Duplicate audit: file SHA-256, decoded-pixel SHA-256, 64-bit dHash and 32×32 grey normalised cross-correlation, with the near-duplicate threshold calibrated visually for this dataset (NCC ≥ 0.97). Confirmed duplicate groups were kept within one partition.
- Partition: record-level membership lock (`461df949…`, sealed and approved): train 29,118 / val 6,251 / test 6,252, class-stratified. **No patient, specimen or slide identifiers are available, so independence is image-level only**, and all estimates are expected to be optimistic relative to patient-level evaluation.
- **TXL-PBC** (detection): official split audited; leaks across the official partitions were found and adjudicated before a new lock was built (`LAYER_03_DETECTOR_REPORT.md`).

## 2. Methods
### 2.1 Detection (Layer 03)
YOLO11s trained with Ultralytics on the locked TXL-PBC split (seed 42, 100 epochs). The checkpoint was selected on val. The locked test was evaluated once, with access logged.

### 2.2 Classification ladder (Layers 05–06)
- Ladder: ResNet-50 → EfficientNet-B0 → ViT-S/16 → ViT-S/16 + global-local attention (GLA) on patch tokens → + supervised contrastive loss (SupCon, λ 0.5, τ 0.07). Exactly one factor changes per step.
- Common recipe: 224 px; ImageNet-pretrained weights; AdamW lr 3e-4, weight decay 1e-4; 1 warm-up epoch then cosine; batch 64; fp16 AMP with loss scaling; at most 15 epochs with early stopping on val loss (patience 4); seed 42.
- Augmentation: decode-once uint8 cache with GPU flips, 90° rotations and mild brightness changes.
- Code frozen at one commit for the whole ladder.
- Frozen-feature control: ImageNet ResNet-50 pooled features with a standardised logistic regression fitted on train only.

### 2.3 Calibration (Layer 07)
Single-temperature scaling. Val was split 50/50 by a hash-ordered, class-stratified rule; T was fitted on one half (LBFGS on log T) and ECE (15-bin, top-label), NLL and Brier were reported on the other. Test logits were never used for calibration.

### 2.4 Statistics
- 95 % CIs from 2,000 class-stratified bootstrap resamples of val images.
- Model comparisons use **paired** resamples, with the same images for both models.
- Intervals ignore patient/slide clustering (no identifiers). Seed variance is estimated separately from seeds 42–44 **[PENDING]**.

### 2.5 Population topology (Layer 08; pre-registered)
- Population unit: synthetic bags of val cells with known composition, because no real population unit exists.
- Factorial design: types k ∈ {1, 2, 4, 8} × Dirichlet α ∈ {0.3, 3} × size n ∈ {100, 300} × 10 replicates = 160 bags; eligible types are those with ≥ 300 val cells.
- Descriptors: classify-then-count entropy (B1), dispersion (B2), and H0/H1 persistence entropy, total H0 persistence and kNN-graph modularity (Vietoris–Rips, gudhi; PCA-20 fitted on train).
- Questions: Spearman ρ with true entropy, 5-fold CV R², split-half reliability, size confound. Exploratory follow-up: fixed n = 100.

### 2.6 Simulated rare-cell screening (Layer 09; pre-registered)
- Reference types: segmented and band neutrophils, lymphocytes, monocytes, eosinophils, basophils. Targets, each evaluated separately: myeloblast, atypical promyelocyte, hairy cell.
- Detectors fitted on train reference cells (PCA-50): distance to centre, Mahalanobis, kNN-5, IsolationForest, Deep SVDD.
- Features: label-free frozen ImageNet; EfficientNet-B0 trained without target classes **[PENDING]**; EfficientNet-B0 trained with them (optimistic upper reference).
- Thresholds at FPR 1 % and 0.1 % were set on one val half and assessed on the other.
- Bag alerts used an independent-cell binomial model (N = 10,000; prevalence 0, 10⁻⁴, 10⁻³, 10⁻²).

### 2.7 Biology-prior graph (Layer 10)
Hand-curated, cohort-level edges with full provenance (WHO-HAEM5 Table 7; Tiacci et al. 2011), kept separate from image observations. No edge links an image or label to a mutation.

### 2.8 Review assistant (Layer 12; research use only)
- Purpose: an assistant that proposes a label for every white cell and routes uncertain cells to a qualified reviewer, who makes every decision. It is not an autonomous classifier and makes no diagnostic statement.
- Pipeline: YOLO11s WBC detection (Layer 03) → crop with margin 0.67, matched to the MLL23 training framing (median box/image side 0.60; margin fixed on val) → the val-selected classifier → softmax with the val-fitted temperature.
- A cell goes to review if any of these hold: top-class probability below a threshold; margin to the runner-up below a threshold; detector confidence below 0.5; its suggested class is in a reviewer-chosen always-review list (blasts, atypical promyelocytes, hairy cells, neoplastic lymphocytes); or its nearest training reference cell has low similarity (the "unfamiliar appearance" check, cut-off at the 1st percentile of val similarity).
- Thresholds were chosen on the calib_fit half of val with a fixed target: error among confident cells ≤ 1 %, and ≤ 5 % for every class with ≥ 20 confident cells; the fewest reviews wins. They were reported on the held-out calib_eval half and then applied unchanged, once, to the saved locked-test outputs.
- Explanations: calibrated probability with the two runner-up classes, plain-language review reasons, and the most similar labelled training cells.
- Every queued cell needs a reviewer decision before export. The exported record keeps suggestion and decision side by side for audit.

## 3. Results (validation unless stated)
### 3.1 Detection
Val mAP@0.5:0.95 0.869; **locked test 0.878** (mAP@0.5 0.989; WBC recall 1.000).

### 3.2 Classification
| Model | Bal. acc [95 % CI] | Macro-F1 [95 % CI] | Acc |
|---|---|---|---|
| Frozen ResNet-50 + LR | 0.648 | 0.657 | 0.796 |
| ResNet-50 | 0.795 [0.778, 0.811] | 0.813 [0.796, 0.826] | 0.927 |
| EfficientNet-B0 | 0.856 [0.830, 0.886] | 0.866 [0.831, 0.890] | 0.943 |
| ViT-S/16 | 0.789 [0.773, 0.804] | 0.802 [0.787, 0.816] | 0.928 |
| ViT-S/16 + GLA | 0.845 [0.823, 0.872] | 0.859 [0.831, 0.886] | 0.946 |
| ViT-S/16 + GLA + SupCon | 0.844 [0.821, 0.869] | 0.861 [0.834, 0.887] | 0.949 |

Paired differences in balanced accuracy:
- GLA − ViT-S +0.056 [0.036, 0.082].
- EfficientNet-B0 − ResNet-50 +0.061 [0.035, 0.090].
- EfficientNet-B0 − ViT-S+GLA +0.011 [−0.008, 0.036] (not distinguishable).
- ResNet-50 − ViT-S +0.007 [−0.007, 0.020] (not distinguishable).
- SupCon − (ViT-S+GLA) −0.001 [−0.034, 0.030] (no measurable benefit).

Errors concentrate on the granulocyte maturation continuum and on classes with < 30 val images.

### 3.3 Calibration
All models are mildly over-confident (T = 1.23–1.30). Held-out ECE falls from 0.019–0.029 to 0.008–0.014.

### 3.4 Population topology
Raw persistence descriptors separate bag sizes perfectly (ρ = 0.866, the maximum for a two-level variable). Classify-then-count alone gives CV R² 0.975 (EfficientNet-B0) and 0.954 (ResNet-50). Topology adds +0.002 (EfficientNet-B0, mixed across folds) and +0.018 (ResNet-50, positive in 5/5 folds). With bag size fixed at 100, H1 persistence entropy tracks diversity (ρ = −0.89 on EfficientNet-B0). The added R² is +0.003 for EfficientNet-B0 and +0.019 for ResNet-50, so the ResNet-50 gain survives size control. Topology adds information mainly when the classifier embedding is weaker.

### 3.5 Rare-cell screening
- Label-free features: AUROC 0.60–0.66.
- Target-supervised features: AUROC 0.990–0.9995 (upper reference).
- Target-excluded features and Deep SVDD: **[PENDING]**.
- A threshold set for 1 % FPR on about 1,400–2,000 reference cells gave 1.4 % on held-out cells, which produced a 98.5 % false-alert rate in 10,000-cell bags at prevalence 0. No configuration separated prevalence 10⁻³ from 0.

### 3.6 Locked test (classification) — **[PENDING]** (pre-registered rule, `docs/DECISIONS.md`)

### 3.7 Review assistant — **[PENDING: selected model]**
- Routing on single-cell images, for EfficientNet-B0 s42 (to be replaced by the val-selected model). On the held-out val half, 22.8 % of cells went to review, error among confident cells was 0.66 %, and 91.2 % of classifier errors landed in the review queue. Locked test with the policy fixed beforehand: **[PENDING]**.
- Maturation stages (myelocyte, metamyelocyte, band, promyelocyte) almost always go to review. This matches the known confusions along the granulocyte continuum.
- "Unfamiliar appearance": the 1 % of val cells least similar to any training reference had 39.7 % classifier error, against 5.4 % for the rest.
- Crop framing matters. A tight detector crop (box + 15 %) lost about 0.2 balanced accuracy against the training framing; the margin matched to training framing (0.67) recovered most of it (0.853 vs 0.892 on native images, half-A val).
- Not yet measured: whole-smear performance against reviewer-labelled smears, and reviewer time or accuracy with and without the assistant.

## 4. Discussion points (draft)
1. Leakage control changed conclusions. The earlier detection result on the official TXL-PBC split (mAP@0.5 0.986) contained cross-partition leaks and is not reported.
2. Architecture matters more than the CNN/ViT label: a ViT with local–global attention matches the best CNN.
3. Topology on embeddings needs explicit size control and a strong classify-then-count baseline. Without both it can look informative while measuring cell count.
4. Rare-cell screening claims need FPR estimates from far larger reference sets than typical public datasets provide.

## 5. Limitations
Image-level split (no patient ids); one dataset for classification; single seed per ladder step (seeds 43/44 pending for two models); no external validation (C-NMC pending, MLL-Helmholtz blocked); synthetic bags are not patients; independent-cell bag model.

## References (verified in this project)
1. Khoury JD et al. *Leukemia* 2022;36:1703–1719. doi:10.1038/s41375-022-01613-1
2. Tiacci E et al. *N Engl J Med* 2011;364:2305–2315. doi:10.1056/NEJMoa1014209
3. Shetab Boushehri S et al. *Sci Data* 2025;12:1773. doi:10.1038/s41597-025-06223-x
4. Ruff L et al. Deep One-Class Classification. ICML 2018 — **[verify citation details before submission]**
