# MEM — Results summary (updated 2026-11-17, after the locked test)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Numbers are **validation** results from MLL23 (lock `461df949`: train 29,118 / val 6,251 / test 6,252; **image-level split, no patient ids**) unless marked as locked test. The test partition was read once, on 2026-11-17, after the val-only model selection had been recorded (Layer 11 below). Each line points to its detailed report in `docs/stages/`.

## Layer 03 — Detection (TXL-PBC) → `LAYER_03_DETECTOR_REPORT.md`
YOLO11s WBC/RBC/platelet localisation on a leakage-audited, near-duplicate-adjudicated split (`txl_yolo11s_seed42_e100`). Val: mAP@0.5:0.95 0.869, mAP@0.5 0.987; WBC recall 250/251. **Locked test, evaluated once and logged:** mAP@0.5:0.95 0.878, mAP@0.5 0.989; WBC P 0.995 / R 1.000. (The earlier 0.986 mAP from `PROJECT.ipynb` used a leaky split and is not reported.)

## Layers 05/06 — Single-cell classification, 18 classes → `LAYER_05_06_REPORT.md`
| Model | Bal. acc [95 % CI] | Macro-F1 [95 % CI] | Acc |
|---|---|---|---|
| Frozen ImageNet ResNet-50 + logistic regression | 0.648 | 0.657 | 0.796 |
| ResNet-50 (fine-tuned) | 0.795 [0.778, 0.811] | 0.813 [0.796, 0.826] | 0.927 |
| ViT-S/16 | 0.789 [0.773, 0.804] | 0.802 [0.787, 0.816] | 0.928 |
| **EfficientNet-B0** | **0.856 [0.830, 0.886]** | **0.866 [0.831, 0.890]** | **0.943** |
| ViT-S + GLA | 0.845 [0.823, 0.872] | 0.859 [0.831, 0.886] | 0.946 |
| ViT-S + GLA + SupCon | 0.844 | 0.861 | 0.949 |

- EfficientNet-B0 beats ResNet-50 by +0.061 [0.035, 0.090] and ViT-S by +0.068 [0.042, 0.096] balanced accuracy (paired bootstrap). ResNet-50 and ViT-S are not distinguishable. On seed 42, GLA added +0.056 [0.036, 0.082] to ViT-S (image bootstrap only). Over seeds 42/43/44 the same-seed differences are +0.056, −0.013, +0.057 (mean +0.033), but fixed-seed reruns differ by up to 0.039, so the GLA effect is **inconclusive** (`docs/evidence/vit_seed_results.md`). EfficientNet-B0 vs ViT-S+GLA (seed 42) is a tie (+0.011 [−0.008, 0.036]). Adding SupCon to ViT-S+GLA changes nothing measurable: −0.001 [−0.034, 0.030].
- Errors concentrate on the granulocyte maturation continuum (top confusions: myelocyte → promyelocyte, LGL → lymphocyte, segmented ↔ band; some made with confidence ≥ 0.9) (myelocyte, metamyelocyte, band) and rare classes (reactive lymphocyte n = 5, neoplastic n = 27).
- CIs are image-level and single-seed. **Seed variation (val balanced accuracy, seeds 42/43/44, same frozen code `39199d4`):** EfficientNet-B0 0.856 / 0.855 / 0.828 (mean 0.846, SD 0.016); ResNet-50 0.795 / 0.852 / 0.849 (mean 0.832, SD 0.032). ViT-S 0.789 / 0.832 / 0.803 (mean 0.808, SD 0.022); ViT-S+GLA 0.845 / 0.819 / 0.860 (mean 0.841, SD 0.021) (pre-registered 2026-11-21; three runs re-done 2026-12-02 after an artefact loss; same-seed reruns differed by up to 0.039). The seed spread (up to 0.057) is as large as most single-seed ladder gaps, so the single-seed "EfficientNet-B0 − ResNet-50 +0.061" mostly reflects seed luck: averaged over seeds, the gap is +0.014. All four 3-seed means lie within 0.038; EfficientNet-B0 has the highest mean and smallest SD. SupCon has one seed.
- Early stopping (val loss, patience 4) ended runs before the 15-epoch budget (ResNet-50 s43 after 11 epochs, EfficientNet-B0 s44 after 7); one non-finite AMP gradient step was skipped in ResNet-50 s43 (logged).

## Layer 07 — Calibration → `LAYER_07_CALIBRATION_REPORT.md`
All models are mildly over-confident. Temperature scaling, fitted on half of val and assessed on the other half: ResNet-50 T = 1.30, ECE 0.026 → 0.010; EfficientNet-B0 T = 1.23, 0.019 → 0.008; ViT-S T = 1.25, 0.025 → 0.009; ViT-S+GLA T = 1.30, 0.029 → 0.014.

## Layer 08 — Population topology (synthetic bags) → `LAYER_08_PLAN.md`, `LAYER_08_REPORT.md`
- Pre-registered: on EfficientNet-B0 embeddings, persistent-homology descriptors add +0.002 CV R² over classify-then-count (0.976 → 0.978). H0/H1/total persistence perfectly separate bag sizes (ρ = 0.866, the maximum attainable), so their raw values mainly measure cell count. **Negative result.**
- On ResNet-50 embeddings topology adds +0.018 (0.956 → 0.974), positive in 5/5 paired folds, and +0.019 with bag size fixed.
- **Across 9 embeddings (all seeds and ViT variants):** the topology gain depends on the embedding architecture, not on classification accuracy: EfficientNet-B0 +0.001 to +0.002 (3 seeds), ResNet-50 +0.006 to +0.018 (5/5 folds on every seed), ViT variants +0.012 to +0.022 (5/5 folds), including ViT-S+GLA (seed-42 embedding, val 0.845; 3-seed mean 0.841). The earlier "weaker classifier" reading is withdrawn. Gains stay small (≤ 0.026 R²). Table: `LAYER_08_REPORT.md`.
- Exploratory, with bag size fixed at 100: the size confound is removed and topology tracks diversity (H1 entropy ρ = −0.89), but it stays redundant with classify-then-count (+0.003).

## Layer 09 — Simulated rare-cell screening → `LAYER_09_PLAN.md`, `LAYER_09_REPORT.md`
- Label-free frozen features: AUROC 0.60–0.66 for myeloblast, atypical promyelocyte and hairy cell. **Negative result** for label-free anomaly detection.
- Supervised EfficientNet embeddings: AUROC 0.990–0.9995. Optimistic, because the network was trained on these labels.
- Deep SVDD (fixed config, no collapse): label-free AUROC 0.54–0.57, supervised 0.92–0.995, below the simple baselines on both feature sets, but with more stable held-out FPR.
- Bag-level alerting was brittle: the FPR estimated on about 1,400 reference cells drifted from 1.0 % to 1.4 % on held-out cells, causing a 98.5 % false-alert rate at prevalence 0 for N = 10,000. No setting separated prevalence 10⁻³ from 0.
- **v2, target-excluded features** (EfficientNet-B0 trained without the three target classes; val bal-acc 0.833 on the other 15): AUROC sits between label-free and supervised. Best detector kNN-5: myeloblast 0.850, atypical promyelocyte 0.924, hairy cell 0.691; Deep SVDD 0.55–0.67, again below the simple baselines. At 1 % FPR, kNN-5 still alerted in ~94 % of prevalence-0 bags of 10,000 cells. Supervised features help find cell types never seen in training, but bag-level screening stays limited by false alerts. `runs/layer09_v2/`

## Layer 10 — Biology-prior knowledge graph → `LAYER_10_REPORT.md`
15 nodes, 11 edges, strict-validated: WHO-HAEM5 Table 7 entities and their defining alterations; HCL–BRAF V600E (Tiacci 2011); MLL23 labels. Two label→entity hypotheses are marked UNKNOWN/inferred. No image or label points to a mutation.

## Layer 11 — Model selection and the one-time locked test → `docs/evidence/final_results_layer11.md`
- **Selection (val only, pre-registered):** highest mean val balanced accuracy over seeds; ties within 0.005 go to the simpler model. Means at selection time: EfficientNet-B0 0.846 (3 seeds), ViT-S+GLA 0.845 (1), +SupCon 0.844 (1), ResNet-50 0.832 (3), ViT-S 0.789 (1). **Chosen: EfficientNet-B0** (simplest of the three tied). Post-hoc check (2026-11-27, val only): with 3 seeds ViT-S+GLA averages 0.841 and ViT-S 0.808, so the choice is unchanged (GLA 0.005 below EfficientNet-B0; the pre-registered limitation clause is not triggered).
- **Locked test (every seed-42 ladder run, once, logged; image-level 95 % CI, n = 6,252):**

| Model | Balanced acc. | Accuracy | Macro-F1 | ECE (T from val) |
|---|---|---|---|---|
| ResNet-50 | 0.800 [0.783, 0.816] | 0.934 | 0.814 | 0.020 → 0.008 |
| **EfficientNet-B0 (selected)** | **0.836 [0.821, 0.850]** | **0.945** | **0.834** | 0.015 → 0.009 |
| ViT-S/16 | 0.796 [0.779, 0.811] | 0.932 | 0.806 | 0.020 → 0.005 |
| ViT-S + GLA | 0.817 [0.802, 0.832] | 0.945 | 0.826 | 0.028 → 0.011 |
| ViT-S + GLA + SupCon | 0.818 [0.802, 0.834] | 0.947 | 0.830 | 0.027 → 0.013 |

- Val → test balanced accuracy: EfficientNet-B0 0.856 → 0.836, ViT-S+GLA 0.845 → 0.817, +SupCon 0.844 → 0.818, ResNet-50 0.795 → 0.800, ViT-S 0.789 → 0.796. The three strongest val models dropped 0.02–0.03 (val also chose each checkpoint, so some optimism is expected); the two weakest did not. Paired test differences were not computed (no pre-registered test comparison), so overlapping CIs mean the GLA/SupCon/ResNet ordering on test is not established. Temperatures fitted on val reduce ECE on test for every model.
- This is an internal test from the same source and split as training (no patient ids). It is **not** external validation.

## Layer 12 — Smear review assistant (RUO) → `LAYER_12_REVIEW_ASSISTANT.md`
An assistant that proposes a label for each detected WBC, explains it (calibrated probability, runner-ups, nearest labelled training cells, plain-language review reasons), and routes uncertain cells to the reviewer, who makes every final call. Review rule chosen on one half of val for EfficientNet-B0 s42, reported on the other half (n = 3,120): 22.8 % of cells sent to review, 0.66 % error among auto-suggested cells, 91.2 % of classifier errors caught by the queue. **Locked test, policy fixed beforehand (n = 6,252): 22.7 % sent to review, 0.54 % error among auto-suggested cells, 92.5 % of classifier errors caught.** EfficientNet-B0 s42 is also the Layer 11 selected model, so re-tuning on val gave identical thresholds (0.97 / 0.0; unfamiliar-appearance cut-off 0.912). These are single-cell images, not smear crops; the crop margin was matched to training framing (0.67) after a framing study, but no joint smear-level evaluation exists yet.

## Layer 13 — Patient-level validation (pre-registered) → `docs/evidence/layer13_results.md`
- **13A, AML (RUNX1::RUNX1T1, 32 patients) vs control (60), MLL-Helmholtz:** the fraction of cells suggested as leukaemia-associated types separates the groups completely (AUROC 1.00; narrow margin: highest control 0.061, lowest AML 0.067; blast fraction alone 0.949 [0.889, 0.990]). The pre-registered app rule "any single suspicious cell" is **refuted**: specificity 0.12 (53 of 60 controls flagged). A fraction flag with the threshold chosen on training folds only gives sensitivity 0.91 ± 0.03 and specificity 1.00 (exploratory, nested CV). With 25 cells per patient the median AUROC is still 0.99. The signal comes mainly from cells assigned to "atypical promyelocyte" (alone 0.999), a class that does not literally fit this subtype. Same laboratory as MLL23, image-disjoint, patients not provably disjoint: not external validation. **Negative control (pre-registered 2026-11-19):** image statistics alone (border colour, focus; no classifier) separate the same patients with CV AUROC 0.990 ± 0.003, so 13A does not show added value of the morphology calls; the source of the separation (acquisition or non-leukaemic blood differences) is unresolved.
- **13B, ALL vs normal, C-NMC 2019, patient-disjoint held-out fold (17 ALL, 14 normal):** patient-level AUROC 0.954 [0.866, 1.00]; cell balanced accuracy 0.751. The model is biased towards ALL (normal-cell recall 0.53; at the default 0.5 cut, specificity 6/14). Temperature from 8 val patients made test calibration worse (ECE 0.049 → 0.067).
- **App consequence:** the case flag now uses the suspicious-cell fraction (≥ 10.4 % of ≥ 25 cells), with `insufficient_cells` and `isolated_findings` states. Threshold and minimum come from 13A and are not validated elsewhere.

## Stain-normalisation ablation (objective 1; pre-registered, val only) → `docs/evidence/stain_ablation_results.md`
EfficientNet-B0, frozen recipe, seeds 42/43/44: val balanced accuracy raw 0.846 ± 0.016, Reinhard 0.844 ± 0.005, Macenko 0.843 ± 0.016. All six same-seed differences lie inside the 0.028 seed range: no detectable effect of stain normalisation. Same-source validation only.

## Secondary metrics (exploratory, from saved outputs) → `docs/evidence/secondary_metrics.md`
Balanced accuracy on the 16 classes with ≥ 30 images: selected EfficientNet-B0 val 0.892, locked test 0.894 [0.882, 0.907]; the two smallest classes (reactive lymphocyte n = 5, recall 0 on test; neoplastic lymphocyte n = 27) lower all-class balanced accuracy by 0.06–0.07. C-NMC 13B cell level: weighted F1 0.818, ALL F1 0.888, normal F1 0.667, cell AUROC 0.849 (not comparable to challenge test-set papers).

## Not claimed
Clinical diagnosis, MRD detection, genomic clonality, external validation. Patient-level results exist only for one AML subtype in one laboratory (13A) and for pre-segmented ALL cells (13B). MLL23 classification itself remains image-level (no patient ids).

## Still open (needs data or people, not compute)
Whole-smear evaluation of the assistant against reviewer-labelled smears; a partition-isolated cohort from another laboratory (other AML subtypes, MDS and reactive controls) to validate the case flag; a reader study (reviewer time and accuracy with vs without the assistant).

## Task 4 and Layer 14 (2026-12-02, pre-registered 2026-11-27; val only)
- **HED-light colour augmentation (EfficientNet-B0, MLL23):** 0.864 / 0.840 / 0.850 (mean 0.851 ± 0.012) vs raw 0.846 ± 0.016; same-seed differences +0.008, −0.015, +0.022, inside the 0.028 seed range → no detectable effect.
- **C-NMC leakage CV (42 patients, 5 folds):** patient-grouped 0.811 ± 0.145 vs cell-random 0.942 ± 0.013; +0.132 < pre-registered threshold 0.291 → "not detected at this size". Exploratory: leaky estimate higher and ~11× less variable. `docs/evidence/final_gpu_results.md`.
