# DRAFT — MEM: leakage-controlled evaluation of morphology representations, population topology and simulated rare-cell screening on single-cell blood images

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
> Working draft generated from the repository's reports (`docs/stages/*`, `docs/RESULTS_SUMMARY.md`). Every number is copied from a run artefact; items marked **[PENDING]** are not yet available. Locked-test numbers were added on 2026-11-17; Layer 13 on 2026-11-18. Authors: Nikhil S A, Shreya Maiti; guide: Dr. T. Poongodi (order and affiliations to be confirmed by the team).

## Abstract (draft)
We present MEM, a research framework for single-cell peripheral-blood morphology that treats leakage prevention as a primary experimental control. On MLL23 (18 cell-type classes, 41,621 images; image-level split because no patient identifiers are released), fine-tuned CNN and ViT backbones reach validation balanced accuracy 0.79–0.86. Global-local attention over ViT-S gave +0.056 on one seed and +0.033 on average over three, which is within the run-to-run variation of the training (up to 0.039 between reruns with the same seed); the effect is inconclusive. Frozen ImageNet features reach 0.65. Persistent-homology descriptors of synthetic cell populations are dominated by cell count and add little beyond classify-then-count. Three training seeds show that seed variation (up to 0.057 balanced accuracy) is as large as most architecture differences. Under a pre-registered, validation-only rule, EfficientNet-B0 was selected; on the locked internal test it reaches balanced accuracy 0.836 [0.821, 0.850] (accuracy 0.945). A review assistant built on it, with thresholds fixed on validation, sends 22.7 % of test cells to human review, leaves 0.54 % error among the cells it labels confidently, and routes 92.5 % of its errors to the reviewer. Label-free anomaly detection does not find rare target cell types (AUROC ≤ 0.66). Features trained without those types reach AUROC 0.69–0.92, but bag-level screening remains limited by false-alert rates. In a pre-registered patient-level test on 92 patients from the same laboratory (one AML subtype vs controls), the fraction of suspicious cells separated the groups completely (AUROC 1.00, narrow margin), but a pre-registered negative control showed that simple image statistics without a classifier separate the same cohorts almost as well (AUROC 0.990), so the source of the separation is unresolved; a per-cell "any suspicious cell" rule flagged 88 % of controls. On C-NMC 2019 (pre-segmented ALL cells, 31 held-out patients) patient-level AUROC was 0.954 [0.866, 1.00]. External validation across laboratories and subtypes is still needed.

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
- Intervals ignore patient/slide clustering (no identifiers). Seed variance was estimated from seeds 42–44 for EfficientNet-B0, ResNet-50, ViT-S and ViT-S+GLA (same frozen code; ViT seeds 43/44 pre-registered 2026-11-21 for reporting only); SupCon has one seed.
- Model selection (pre-registered, `docs/DECISIONS.md` 2026-11-14): highest mean val balanced accuracy over available seeds; ties within 0.005 go to the simpler model. Selection read val metrics only and was recorded before the test was read. Every seed-42 ladder run was then evaluated once on the test partition, and each access was logged.

### 2.5 Population topology (Layer 08; pre-registered)
- Population unit: synthetic bags of val cells with known composition, because no real population unit exists.
- Factorial design: types k ∈ {1, 2, 4, 8} × Dirichlet α ∈ {0.3, 3} × size n ∈ {100, 300} × 10 replicates = 160 bags; eligible types are those with ≥ 300 val cells.
- Descriptors: classify-then-count entropy (B1), dispersion (B2), and H0/H1 persistence entropy, total H0 persistence and kNN-graph modularity (Vietoris–Rips, gudhi; PCA-20 fitted on train).
- Questions: Spearman ρ with true entropy, 5-fold CV R², split-half reliability, size confound. Exploratory follow-up: fixed n = 100.
- MTDI (formerly MCDS) is reported as its components only. No weighted composite is defined, because the weights have no validation target and the components are on different scales (DECISIONS 2026-11-19).

### 2.6 Simulated rare-cell screening (Layer 09; pre-registered)
- Reference types: segmented and band neutrophils, lymphocytes, monocytes, eosinophils, basophils. Targets, each evaluated separately: myeloblast, atypical promyelocyte, hairy cell.
- Detectors fitted on train reference cells (PCA-50): distance to centre, Mahalanobis, kNN-5, IsolationForest, Deep SVDD.
- Features: label-free frozen ImageNet; EfficientNet-B0 trained without the three target classes (same recipe, seed 42); EfficientNet-B0 trained with them (optimistic upper reference).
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

### 2.9 Patient-level validation (Layer 13; pre-registered)
Protocol fixed before data access (DECISIONS 2026-11-17 19:00 UTC). **13A:** MLL-Helmholtz (TCIA 10.7937/6PPE-4020; local subset: 60 control and 32 RUNX1::RUNX1T1 patients), scored with the frozen selected model. Images within dHash Hamming ≤ 4 of any MLL23 image were excluded (1,032 of 34,708). Primary metric: patient-level AUROC of the suspicious-cell fraction (cells whose top class is myeloblast, atypical promyelocyte, hairy cell or neoplastic lymphocyte with p ≥ 0.5). Secondary: logistic regression on the 18-class composition in patient-stratified 5-fold CV (5 seeds), and the "any suspicious cell" rule. **13B:** C-NMC 2019 (TCIA 10.7937/tcia.2019.dc64i46r) training folds: EfficientNet-B0 trained on folds 0+1 (patient-disjoint val split, 8 patients) and evaluated once on official fold 2 (31 patients). Primary metric: patient-level AUROC of the mean cell probability. Exploratory follow-ups (cell-count dependence, a fraction flag with nested threshold choice, class contributions) were specified before they were computed (DECISIONS 2026-11-18 15:45 UTC).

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
- GLA − ViT-S +0.056 [0.036, 0.082] (seed 42, image bootstrap only; inconclusive over three seeds, see 3.6).
- EfficientNet-B0 − ResNet-50 +0.061 [0.035, 0.090].
- EfficientNet-B0 − ViT-S+GLA +0.011 [−0.008, 0.036] (not distinguishable).
- ResNet-50 − ViT-S +0.007 [−0.007, 0.020] (not distinguishable).
- SupCon − (ViT-S+GLA) −0.001 [−0.034, 0.030] (no measurable benefit).

Errors concentrate on the granulocyte maturation continuum and on classes with < 30 val images.

### 3.3 Calibration
All models are mildly over-confident (T = 1.23–1.30). Held-out ECE falls from 0.019–0.029 to 0.008–0.014.

### 3.4 Population topology
Raw persistence descriptors separate bag sizes perfectly (ρ = 0.866, the maximum for a two-level variable). Classify-then-count alone gives CV R² 0.975 (EfficientNet-B0) and 0.954 (ResNet-50). Topology adds +0.002 (EfficientNet-B0, mixed across folds) and +0.018 (ResNet-50, positive in 5/5 folds). With bag size fixed at 100, H1 persistence entropy tracks diversity (ρ = −0.89 on EfficientNet-B0). The added R² is +0.003 for EfficientNet-B0 and +0.019 for ResNet-50, so the ResNet-50 gain survives size control. Over nine embeddings (three seeds each for EfficientNet-B0 and ResNet-50, plus three ViT variants), the gain depends on architecture rather than accuracy: EfficientNet-B0 +0.001 to +0.002, ResNet-50 +0.006 to +0.018, ViT variants +0.012 to +0.022 (5/5 folds positive for every ResNet and ViT embedding), including ViT-S+GLA, whose val balanced accuracy (0.845) matches EfficientNet-B0. Topology adds a small, architecture-dependent amount of information beyond classify-then-count.

### 3.5 Rare-cell screening
- Label-free features: AUROC 0.60–0.66.
- Target-supervised features: AUROC 0.990–0.9995 (upper reference).
- Target-excluded features (the classifier never saw the target classes): best detector kNN-5, AUROC 0.850 (myeloblast), 0.924 (atypical promyelocyte), 0.691 (hairy cell); Deep SVDD 0.548–0.666, below the simple baselines on every feature set. Trained features thus help detect unseen abnormal types, unevenly across types.
- With target-excluded features at the 1 % FPR operating point, kNN-5 still alerted in about 94 % of prevalence-0 bags of 10,000 cells.
- A threshold set for 1 % FPR on about 1,400–2,000 reference cells gave 1.4 % on held-out cells, which produced a 98.5 % false-alert rate in 10,000-cell bags at prevalence 0. No configuration separated prevalence 10⁻³ from 0.

### 3.6 Seed variation, selection and the locked test (classification)
Validation balanced accuracy over seeds 42/43/44: EfficientNet-B0 0.856 / 0.855 / 0.828 (mean 0.846, SD 0.016); ResNet-50 0.795 / 0.852 / 0.849 (mean 0.832, SD 0.032). ViT-S 0.789 / 0.832 / 0.803 (mean 0.808, SD 0.022); ViT-S+GLA 0.845 / 0.819 / 0.860 (mean 0.841, SD 0.021). Three of these runs were repeated with identical code and seeds after their files were lost; the repeats differed from the first runs by −0.039 to +0.039, so training is not reproducible to better than about 0.04 on this split. Averaged over seeds, EfficientNet-B0 leads ResNet-50 by 0.014, not the 0.061 seen with seed 42 alone. The GLA − ViT-S difference is +0.056, −0.013 and +0.057 on seeds 42–44 (mean +0.033); against run-to-run noise of up to 0.039, this is inconclusive. The seed-42 paired bootstrap captured image sampling, not training variation. Single-seed ladder gaps of this size should not be read as architecture effects.

Selection: EfficientNet-B0 (mean 0.846), ViT-S+GLA (0.845) and +SupCon (0.844) were tied within 0.005; the rule chose the simplest, EfficientNet-B0. With three seeds the ViT means are 0.808 (ViT-S) and 0.841 (ViT-S+GLA), so the choice stands (checked on val only; the test was not re-read).

| Model (seed 42) | Test bal. acc [95 % CI] | Test macro-F1 [95 % CI] | Test acc | Test ECE, T from val |
|---|---|---|---|---|
| ResNet-50 | 0.800 [0.783, 0.816] | 0.814 [0.798, 0.829] | 0.934 | 0.020 → 0.008 |
| **EfficientNet-B0 (selected)** | **0.836 [0.821, 0.850]** | **0.834 [0.821, 0.847]** | **0.945** | 0.015 → 0.009 |
| ViT-S/16 | 0.796 [0.779, 0.811] | 0.806 [0.792, 0.820] | 0.932 | 0.020 → 0.005 |
| ViT-S/16 + GLA | 0.817 [0.802, 0.832] | 0.826 [0.810, 0.839] | 0.945 | 0.028 → 0.011 |
| ViT-S/16 + GLA + SupCon | 0.818 [0.802, 0.834] | 0.830 [0.815, 0.844] | 0.947 | 0.027 → 0.013 |

n = 6,252 test images; image-level class-stratified bootstrap. The three strongest val models lost 0.02–0.03 balanced accuracy on test, consistent with val having also chosen each checkpoint. Val-fitted temperatures transferred: test ECE fell for every model. This is an internal held-out test from the same source, not external validation.

### 3.7 Review assistant (selected model: EfficientNet-B0 s42)
- Thresholds chosen on val (top-1 calibrated probability ≥ 0.97; margin not needed). Re-running the choice for the selected model reproduced them exactly.

| Measure | Val held-out half (n = 3,120) | Locked test, policy fixed beforehand (n = 6,252) |
|---|---|---|
| Cells sent to review | 22.8 % | 22.7 % |
| Error among confident (auto-suggested) cells | 0.66 % | 0.54 % |
| Classifier errors routed to review | 91.2 % | 92.5 % |
| Accuracy before review | 0.942 | 0.945 |

- The routing behaviour carried over from val to test. Roughly 1 in 4–5 cells needs a human look, and about 1 in 185 cells labelled confidently is wrong.
- Maturation stages (myelocyte, metamyelocyte, band, promyelocyte) almost always go to review. This matches the known confusions along the granulocyte continuum.
- "Unfamiliar appearance": the 1 % of val cells least similar to any training reference had 39.7 % classifier error, against 5.4 % for the rest.
- Crop framing matters. A tight detector crop (box + 15 %) lost about 0.2 balanced accuracy against the training framing; the margin matched to training framing (0.67) recovered most of it (0.853 vs 0.892 on native images, half-A val).
- Not yet measured: whole-smear performance against reviewer-labelled smears, and reviewer time or accuracy with and without the assistant.

### 3.8 Patient-level validation (Layer 13)
- **13A (92 patients):** the suspicious-cell fraction separated AML from controls completely (AUROC 1.00; highest control 0.061, lowest AML 0.067; the bootstrap CI is degenerate). Blast fraction alone: 0.949 [0.889, 0.990]. The composition model reached CV AUROC 1.00 in every seed. The pre-registered "any suspicious cell" rule failed: sensitivity 1.00 but specificity 0.12 (53 of 60 controls had at least one such cell).
- Exploratory: a fraction threshold chosen on training folds only gave sensitivity 0.91 ± 0.03 and specificity 1.00. With 10, 25 and 50 cells per patient, median AUROC was 0.94, 0.99 and 1.00. The signal came mostly from the "atypical promyelocyte" class (AUROC 0.999 alone, 0.921 without it), although the tested subtype is not APL.
- **Negative control (pre-registered):** image statistics without a classifier (border colour and variability, focus, image size) separated the same 92 patients with patient CV AUROC 0.990 ± 0.003 [0.968, 0.999]. Image size was identical across groups; focus (0.876) and border brightness (0.75–0.81) carried the signal. The 13A separation therefore does not demonstrate added value of the classifier's morphology calls, and its source (acquisition differences or non-leukaemic blood differences between cohorts) is unresolved.
- **13B (31 held-out patients):** patient-level AUROC 0.954 [0.866, 1.00]; cell balanced accuracy 0.751 [0.736, 0.766] with normal-cell recall 0.53. At the default 0.5 cut, all 17 ALL patients but only 6 of 14 normal patients were classified correctly. Temperature fitted on val worsened test ECE (0.049 → 0.067).

### 3.9 Stain normalisation (pre-registered ablation, validation only)
With everything else fixed (EfficientNet-B0, seed 42), Reinhard normalisation fitted on 500 training images gave val balanced accuracy 0.850 against 0.856 without normalisation (macro-F1 0.858 vs 0.866). Macenko normalisation gave 0.859 (macro-F1 0.857). Over three seeds (42/43/44), val balanced accuracy was 0.846 ± 0.016 raw, 0.844 ± 0.005 with Reinhard and 0.843 ± 0.016 with Macenko; every same-seed difference (Reinhard −0.016 to +0.015, Macenko −0.013 to +0.003) is inside the raw seed range (0.028). We detect no effect of stain normalisation on this single-laboratory dataset; its value for cross-site data is untested. A colour-augmentation arm (HED-light, Tellez et al. 2019 settings; pre-registered 2026-11-27) gave 0.851 ± 0.012; its same-seed differences from raw (+0.008, −0.015, +0.022) are also inside the seed range, so neither normalisation nor colour augmentation changed validation performance detectably.

### 3.10 Patient leakage on C-NMC (Layer 14, pre-registered)
On the 42 C-NMC development patients (official fold 2 excluded), 5-fold CV with EfficientNet-B0 gave validation balanced accuracy 0.811 ± 0.145 with patient-disjoint folds and 0.942 ± 0.013 with cell-random folds, in which every validation patient also contributed training cells. The difference (+0.132) did not reach the pre-registered threshold (2 × grouped SD = 0.291), so leakage inflation is reported as not detected at this size. Exploratory: the grouped estimate varied widely between folds (0.582–0.919) while the leaky estimate did not, i.e. patient leakage produced a higher and much less variable estimate; with five folds of about eight patients the comparison is under-powered.

## 4. Discussion points (draft)
1. Leakage control changed conclusions. The earlier detection result on the official TXL-PBC split (mAP@0.5 0.986) contained cross-partition leaks and is not reported.
2. Single-seed architecture gains are unreliable on this split: on seed 42, local–global attention gave +0.056 over plain ViT-S with a tight image-bootstrap interval, but over three seeds the gain averaged +0.033 with one seed negative, and reruns with the same seed moved by up to 0.039. We make no claim about GLA beyond "possible benefit within training noise"; EfficientNet-B0 still had the highest 3-seed mean (0.846 vs 0.841).
3. Seed variation is a first-order effect. ResNet-50 moved by 0.057 balanced accuracy across seeds, more than most ladder steps; single-seed ablation tables on datasets of this size can mislead.
4. Topology on embeddings needs explicit size control and a strong classify-then-count baseline. Without both it can look informative while measuring cell count.
5. Rare-cell screening claims need FPR estimates from far larger reference sets than typical public datasets provide.
6. A conservative review rule makes a modest classifier usable as an assistant: thresholds fixed on val held on the locked test (22.7 % reviewed, 0.54 % error among confident calls). Whether this saves reviewer time on whole smears is untested.
7. Case-level rules must be validated at the case level. A rule that looks prudent per cell ("refer if any blast-like cell") flagged 88 % of control patients, because a few hundred cells almost guarantee at least one misclassification. Fractions with a minimum cell count behave far better.
8. Cell-type names inherited from a reference dataset can mislead: in 13A the AML signal sat in a class named after a different leukaemia. Interfaces should present such labels as morphology categories, not findings.

## 5. Limitations
Image-level split (no patient ids); one dataset for classification; three seeds for the two CNNs and two ViT variants, one for SupCon; review-assistant figures come from single-cell images, not detector crops from whole smears, and do not model reviewer accuracy; no external validation: the patient-level cohort (13A) comes from the same laboratory as MLL23 and covers one AML subtype without hard negatives (MDS, reactive states); its case-flag threshold was derived on the same cohort, and image statistics alone separate that cohort (AUROC 0.990), so acquisition or non-leukaemic differences may drive the separation; the MLL-Helmholtz licence is not yet recorded; 13B uses pre-segmented cells, not smear fields, and its model is biased towards ALL; synthetic bags are not patients; independent-cell bag model.

## References (verified in this project)
1. Khoury JD et al. *Leukemia* 2022;36:1703–1719. doi:10.1038/s41375-022-01613-1
2. Tiacci E et al. *N Engl J Med* 2011;364:2305–2315. doi:10.1056/NEJMoa1014209
3. Shetab Boushehri S et al. *Sci Data* 2025;12:1773. doi:10.1038/s41597-025-06223-x
4. Ruff L et al. Deep One-Class Classification. ICML 2018 — **[verify citation details before submission]**
5. Gupta R, Gehlot S, Gupta A. C-NMC: B-lineage acute lymphoblastic leukaemia: A blood cancer dataset. *Med Eng Phys* 2022;103:103793. doi:10.1016/j.medengphy.2022.103793 (dataset: TCIA doi:10.7937/tcia.2019.dc64i46r)
6. MLL-Helmholtz AML cytomorphology collection, TCIA doi:10.7937/6PPE-4020 — **[data citation text and licence to be copied from the TCIA page]**
