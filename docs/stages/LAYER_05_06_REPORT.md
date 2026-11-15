# Layers 05–06 — Single-Cell Representation Learning on MLL23 (in progress)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Task: 18-class cell-*type* classification (MLL23). Labels are the dataset's original class folders; no disease label is attached to any cell.
Data: lock `461df949…` (train 29,118 / val 6,251 / test 6,252), **image-level split (no patient ids)**: numbers are expected to be optimistic relative to patient-level evaluation.
All numbers below are **validation** results (checkpoint selected by lowest val loss). The test partition has not been accessed.

## 1. Protocol (identical for every run unless stated)
- Code frozen at `39199d4` for the whole ablation ladder (ResNet-50 baseline ran at `ecf4994`; the only change between them is the SupCon fp32 fix, which ResNet-50 does not use).
- 224×224, decode-once uint8 cache, GPU augmentation (flips, 90° rotations, mild brightness); ImageNet-pretrained backbones; AdamW lr 3e-4, wd 1e-4, 1 warm-up epoch then cosine; batch 64; fp16 AMP with GradScaler; ≤15 epochs, early stopping on val loss (patience 4); seed 42; single T4, 1 CPU.
- Metrics: accuracy, balanced accuracy (mean per-class recall), macro-F1, per-class P/R/F1, confusion matrix.

## 2. Results (val, n = 6,251)

| Run | Backbone | GLA | SupCon | Acc | Bal. acc | Macro-F1 | Best epoch / ran | Status |
|---|---|---|---|---|---|---|---|---|
| `mll23_resnet50_s42` | ResNet-50 | – | – | **0.927** | **0.795** | **0.813** | 2 / 7 (early stop) | done |
| `mll23_probe_resnet50_imagenet` | frozen ResNet-50 + logistic regression | – | – | 0.796 | 0.648 | 0.657 | – (LBFGS converged) | done |
| `mll23_efficientnet_b0_s42` | EfficientNet-B0 | – | – | **0.943** | **0.856** | **0.866** | 3 / 8 (early stop) | done |
| `mll23_vit_small_s42` | ViT-S/16 | – | – | 0.928 | 0.789 | 0.802 | 5 / 10 (early stop) | done |
| `mll23_vit_small_gla_s42` | ViT-S/16 | ✓ | – | 0.946 | 0.845 | 0.859 | 10 / 15 | done |
| `mll23_vit_small_gla_supcon_s42` | ViT-S/16 | ✓ | ✓ (λ 0.5, τ 0.07) | 0.949 | 0.844 | 0.861 | 10 / 15 (by combined val loss) | done (rerun after the interrupt incident; see DECISIONS) |

ResNet-50 run: 2026-11-14 08:03–08:28 UTC, ~2 min 45 s/epoch, GPU ~90 % utilised; best checkpoint sha256 `3dc4d85d…`; 2 optimizer steps skipped by the AMP loss scaler (non-finite gradients, logged).

### 2.1 ResNet-50 per-class recall (val)
Weakest: lymphocyte_reactive 0/5 (0.000), metamyelocyte 0.493 (n 73), lymphocyte_neoplastic 0.556 (n 27), myelocyte 0.619 (n 113), neutrophil_band 0.625 (n 104), lymphocyte_large_granular 0.687 (n 278).
Strongest: promyelocyte_atypical 0.997, hairy_cell 0.996, plasma_cell 0.992, eosinophil 0.992, normoblast 0.987, neutrophil_segmented 0.982.

Reading: errors concentrate on (a) the granulocyte maturation continuum (myelocyte → metamyelocyte → band), whose boundaries are gradual, and (b) rare classes. The 0.13 gap between accuracy and balanced accuracy is driven by these. Classes with < 30 val images (reactive 5, neoplastic 27) have very wide uncertainty.

### 2.2 EfficientNet-B0 per-class recall (val)
Weakest: lymphocyte_reactive 2/5 (0.400), myelocyte 0.628 (n 113), metamyelocyte 0.630 (n 73), neutrophil_band 0.683 (n 104), lymphocyte_neoplastic 0.741 (n 27).
Same weak set as ResNet-50; EfficientNet-B0 is better on every one of them (single seed, no CIs yet).

### 2.2b ViT-S/16 per-class recall (val)
Weakest: lymphocyte_reactive 0/5, myelocyte 0.354 (n 113), neutrophil_band 0.538 (n 104), metamyelocyte 0.575 (n 73), lymphocyte_neoplastic 0.593 (n 27).
Reading: at 224 px with the same budget and recipe, ViT-S is on par with ResNet-50 in accuracy but lower in balanced accuracy than both CNNs, mainly from myelocyte (0.354 vs 0.62–0.63). Single seed; the recipe (lr 3e-4, ≤15 epochs) was not tuned per backbone, which typically disadvantages ViTs. This baseline is the reference for the GLA and SupCon steps.

### 2.2c ViT-S/16 + GLA per-class recall (val)
Weakest: lymphocyte_reactive 1/5 (0.200), metamyelocyte 0.603 (n 73), neutrophil_band 0.625 (n 104), lymphocyte_neoplastic 0.704 (n 27), myelocyte 0.726 (n 113).
Reading: adding global-local attention on the patch tokens (the only change from ViT-S) raises balanced accuracy from 0.789 to 0.845. The largest single gain is myelocyte recall, 0.354 → 0.726. Best val loss came at epoch 10 (epoch 5 for plain ViT-S), so the GLA head keeps improving longer. GLA attention maps are not evidence of nucleus or chromatin biology (no such validation was done).

### 2.2d ViT-S/16 + GLA + SupCon per-class recall (val)
Weakest: lymphocyte_reactive 1/5 (0.200), neutrophil_band 0.577 (n 104), lymphocyte_neoplastic 0.667 (n 27), metamyelocyte 0.671 (n 73), myelocyte 0.752 (n 113).
Reading: adding SupCon to ViT-S+GLA leaves balanced accuracy unchanged (0.844 vs 0.845) at this budget. Checkpoint selection used the combined (CE + λ·SupCon) val loss, as pre-specified for this step; whether selecting on the CE term alone would change the checkpoint is not examined. Best checkpoint sha256 `39be8175…`.

### 2.3 Frozen-feature baseline (linear probe)
Frozen ImageNet ResNet-50 pooled features (2048-d), StandardScaler + multinomial logistic regression fitted on train only. Val: acc 0.796, bal-acc 0.648, macro-F1 0.657. Weakest: reactive 0/5, neoplastic 0.333, band 0.337, metamyelocyte 0.342, myelocyte 0.469.
Reading: fine-tuning adds +0.13 (ResNet-50) to +0.21 (EfficientNet-B0) balanced accuracy over frozen ImageNet features, so the generic features alone do not separate the maturation stages.

### 2.4 Observations to carry into the ladder
- Best val loss arrives early (epoch 2–3) and later epochs only raise val loss; selection by val loss may stop before val accuracy peaks. This is the pre-registered rule and is not changed mid-ladder.
- Post-hoc output dump (`scripts/dump_val_logits.py`, commit `dc6b448`) reproduced EfficientNet-B0's reported val accuracy exactly (0 differing predictions), so the dumped logits/embeddings are the reported model.

### 2.5 Bootstrap 95 % CIs and paired differences (`d4c2dd0`, 2,000 draws, val image resampling stratified by class)
| Run | Acc | Bal. acc | Macro-F1 |
|---|---|---|---|
| ResNet-50 | 0.927 [0.921, 0.933] | 0.795 [0.778, 0.811] | 0.813 [0.796, 0.826] |
| EfficientNet-B0 | 0.943 [0.938, 0.948] | 0.856 [0.830, 0.886] | 0.866 [0.831, 0.890] |
| ViT-S/16 | 0.928 [0.922, 0.933] | 0.789 [0.773, 0.804] | 0.802 [0.787, 0.816] |
| ViT-S+GLA | 0.946 [0.940, 0.951] | 0.845 [0.823, 0.872] | 0.859 [0.831, 0.886] |
| ViT-S+GLA+SupCon | 0.949 [0.944, 0.954] | 0.844 [0.821, 0.869] | 0.861 [0.834, 0.887] |

Paired differences on the same resampled images:
- EfficientNet-B0 − ResNet-50: bal-acc **+0.061 [0.035, 0.090]**, macro-F1 +0.053 [0.018, 0.078]; 0 of 2,000 draws ≤ 0.
- EfficientNet-B0 − ViT-S: bal-acc **+0.068 [0.042, 0.096]**, macro-F1 +0.064 [0.029, 0.088]; 0 of 2,000 draws ≤ 0.
- ResNet-50 − ViT-S: bal-acc +0.007 [−0.007, 0.020]; macro-F1 +0.011 [−0.003, 0.024]. **Not distinguishable.**

- ViT-S+GLA − ViT-S: bal-acc **+0.056 [0.036, 0.082]**, macro-F1 +0.057 [0.029, 0.084]; 0 of 2,000 draws ≤ 0. ViT-S+GLA: bal-acc 0.845 [0.823, 0.872].
- EfficientNet-B0 − ViT-S+GLA: bal-acc +0.011 [−0.008, 0.036]; accuracy −0.003 [−0.009, 0.003]. **Not distinguishable.**
- ViT-S+GLA+SupCon − ViT-S+GLA: bal-acc **−0.001 [−0.034, 0.030]** (53 % of draws ≤ 0), macro-F1 +0.002 [−0.035, 0.042], accuracy +0.003 [−0.002, 0.008]. **No measurable benefit from SupCon** at this budget (λ 0.5, τ 0.07, ≤15 epochs, one seed). (`MyDrive/MEM/runs/layer07/bootstrap_ci_ladder.json`, 2,000 class-stratified paired resamples; SupCon outputs from a CPU fp32 dump checked against GPU reproduction.)

Image-level intervals ignore patient/slide clustering (no ids in MLL23), so they are optimistic. Single training seed: seed-to-seed variance is not included and could be comparable to these gaps.

### 2.5b Seed variance (in progress; frozen code 39199d4, same config, same T4 software stack)
| Run | Val acc | Bal-acc | Macro-F1 | Best epoch (of completed) |
|---|---|---|---|---|
| EfficientNet-B0 s42 | 0.943 | 0.856 | 0.866 | — (see §2.1) |
| EfficientNet-B0 s43 | 0.943 | 0.855 | 0.850 | 4 (9, early stop) |
| ResNet-50 s43 | incomplete: runtime lost at 08:32 UTC after epoch 9 of 15, no val_metrics written | | | |
| EfficientNet-B0 s44, ResNet-50 s44 | not yet run | | | |

EfficientNet-B0 s43 (checkpoint sha 950bcd91…) reproduces s42 on accuracy and balanced accuracy (difference ≤ 0.001); macro-F1 is 0.016 lower. One extra seed is not enough for mean ± sd; that waits for s44. The ResNet-50 s43 partial run is not used and will be rerun from scratch, not resumed, so all seed runs follow the same protocol.

### 2.6 Qualitative error review (EfficientNet-B0, val; `scripts/error_montage.py`, figure `MyDrive/MEM/runs/figures/errors_mll23_efficientnet_b0_s42.png`)
Most frequent confusions:

| True → predicted | Cells |
|---|---|
| myelocyte → promyelocyte | 27 |
| large granular lymphocyte → lymphocyte | 26 |
| segmented → band neutrophil | 20 |
| band → segmented neutrophil | 17 |

All four are adjacent maturation stages or sub-types, where label boundaries are gradual. Several myelocyte → promyelocyte errors are made with confidence ≥ 0.9, so these are systematic boundary disagreements, not low-confidence noise; calibration alone will not flag them. Visual review was by the AI assistant only, so a haematologist's review of these examples is needed before any claim about label noise.

## 3. Interpretation limits
- Single seed per configuration; bootstrap CIs (§2.5) cover image sampling only, not training randomness.
- No patient grouping: model may exploit patient/slide-specific appearance; cross-dataset evaluation (Layer 07) is needed before any generalisation statement.
- Selection by val loss with early stopping; the same val set is used for reporting (standard, but it is not an independent test).

## 4. Execution evidence
- Real ViT patch-token → GLA path executed on GPU (smoke, 2026-11-14): 196 patch tokens (CLS excluded), attention 1×196, finite SupCon loss under AMP, gradients on all 152 backbone parameter tensors.
- Bugs fixed before these runs (all with regression tests): lazily built backbones excluded from the optimizer; labels not moved to device; unused GradScaler; swallowed batch exceptions; SupCon fp16 overflow.
