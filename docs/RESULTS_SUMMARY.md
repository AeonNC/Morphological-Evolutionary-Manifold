# MEM — Results summary (validation-stage evidence, 2026-11-14)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Every number below is a **validation** result from MLL23 (lock `461df949`: train 29,118 / val 6,251 / test 6,252; **image-level split, no patient ids**). The test partition has not been accessed; it is reserved for one locked evaluation in Layer 11. Each line points to its detailed report in `docs/stages/`.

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

- EfficientNet-B0 beats ResNet-50 by +0.061 [0.035, 0.090] and ViT-S by +0.068 [0.042, 0.096] balanced accuracy (paired bootstrap). ResNet-50 and ViT-S are not distinguishable. GLA adds +0.056 [0.036, 0.082] to ViT-S; EfficientNet-B0 vs ViT-S+GLA is a tie (+0.011 [−0.008, 0.036]). Adding SupCon to ViT-S+GLA changes nothing measurable: −0.001 [−0.034, 0.030].
- Errors concentrate on the granulocyte maturation continuum (top confusions: myelocyte → promyelocyte, LGL → lymphocyte, segmented ↔ band; some made with confidence ≥ 0.9) (myelocyte, metamyelocyte, band) and rare classes (reactive lymphocyte n = 5, neoplastic n = 27).
- CIs are image-level and single-seed. **Seed variation (val balanced accuracy, seeds 42/43/44, same frozen code `39199d4`):** EfficientNet-B0 0.856 / 0.855 / 0.828 (mean 0.846, SD 0.016); ResNet-50 0.795 / 0.852 / 0.849 (mean 0.832, SD 0.032). ResNet-50 s42 was its weakest seed. The seed spread (up to 0.057) is as large as most single-seed ladder gaps, so the single-seed "EfficientNet-B0 − ResNet-50 +0.061" mostly reflects seed luck: averaged over seeds, the gap is +0.014. ViT runs have one seed each and their ranking against the CNNs is equally uncertain.
- Early stopping (val loss, patience 4) ended runs before the 15-epoch budget (ResNet-50 s43 after 11 epochs, EfficientNet-B0 s44 after 7); one non-finite AMP gradient step was skipped in ResNet-50 s43 (logged).

## Layer 07 — Calibration → `LAYER_07_CALIBRATION_REPORT.md`
All models are mildly over-confident. Temperature scaling, fitted on half of val and assessed on the other half: ResNet-50 T = 1.30, ECE 0.026 → 0.010; EfficientNet-B0 T = 1.23, 0.019 → 0.008; ViT-S T = 1.25, 0.025 → 0.009; ViT-S+GLA T = 1.30, 0.029 → 0.014.

## Layer 08 — Population topology (synthetic bags) → `LAYER_08_PLAN.md`, `LAYER_08_REPORT.md`
- Pre-registered: on EfficientNet-B0 embeddings, persistent-homology descriptors add +0.002 CV R² over classify-then-count (0.976 → 0.978). H0/H1/total persistence perfectly separate bag sizes (ρ = 0.866, the maximum attainable), so their raw values mainly measure cell count. **Negative result.**
- On ResNet-50 embeddings topology adds +0.018 (0.956 → 0.974), positive in 5/5 paired folds, and +0.019 with bag size fixed. Topology adds information when the classifier embedding is weaker.
- Exploratory, with bag size fixed at 100: the size confound is removed and topology tracks diversity (H1 entropy ρ = −0.89), but it stays redundant with classify-then-count (+0.003).

## Layer 09 — Simulated rare-cell screening → `LAYER_09_PLAN.md`, `LAYER_09_REPORT.md`
- Label-free frozen features: AUROC 0.60–0.66 for myeloblast, atypical promyelocyte and hairy cell. **Negative result** for label-free anomaly detection.
- Supervised EfficientNet embeddings: AUROC 0.990–0.9995. Optimistic, because the network was trained on these labels.
- Deep SVDD (fixed config, no collapse): label-free AUROC 0.54–0.57, supervised 0.92–0.995, below the simple baselines on both feature sets, but with more stable held-out FPR.
- Bag-level alerting was brittle: the FPR estimated on about 1,400 reference cells drifted from 1.0 % to 1.4 % on held-out cells, causing a 98.5 % false-alert rate at prevalence 0 for N = 10,000. No setting separated prevalence 10⁻³ from 0.

## Layer 10 — Biology-prior knowledge graph → `LAYER_10_REPORT.md`
15 nodes, 11 edges, strict-validated: WHO-HAEM5 Table 7 entities and their defining alterations; HCL–BRAF V600E (Tiacci 2011); MLL23 labels. Two label→entity hypotheses are marked UNKNOWN/inferred. No image or label points to a mutation.

## Layer 12 — Smear review assistant (RUO) → `LAYER_12_REVIEW_ASSISTANT.md`
An assistant that proposes a label for each detected WBC, explains it (calibrated probability, runner-ups, nearest labelled training cells, plain-language review reasons), and routes uncertain cells to the reviewer, who makes every final call. Review rule chosen on one half of val for EfficientNet-B0 s42, reported on the other half (n = 3,120): 22.8 % of cells sent to review, 0.66 % error among auto-suggested cells, 91.2 % of classifier errors caught by the queue. These are single-cell images, not smear crops; the end-to-end detector→classifier path is less accurate in a smoke test (framing mismatch under study), and no joint smear-level evaluation exists yet.

## Not claimed
Clinical diagnosis, MRD detection, genomic clonality, patient-level generalisation (no patient ids), external validation (no second partition-isolated dataset yet: C-NMC pending upload, MLL-Helmholtz blocked).

## Remaining before Layer 11 (locked test evaluation)
Seed variance (ResNet-50 s43, both s44); choosing the reported model on val only; then one logged test evaluation per reported model; a second dataset for any external-validation claim.
