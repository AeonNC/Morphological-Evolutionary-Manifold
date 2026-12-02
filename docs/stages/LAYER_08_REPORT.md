# Layer 08 — Synthetic-bag population study: results (EfficientNet-B0 embeddings)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting. Bags are synthetic sets of MLL23 val cells, not patients, specimens or clones. Persistent homology is evaluated only as a descriptor of a cell set.

Plan: `docs/stages/LAYER_08_PLAN.md` (pre-registered, plus Amendment 1 made before any result). Code `941ba86`. Output `MyDrive/MEM/runs/layer08/mll23_efficientnet_b0_s42/{population_study.json,bags.csv}`. 160 bags; PCA-20 fitted on train embeddings (explained variance 0.993); runtime 784 s on Colab CPU. Repeated on ResNet-50 embeddings (§5); exploratory fixed-n analysis in §6.

## Q1 — Spearman ρ with true composition entropy (bootstrap 95 % CI over bags)
| Descriptor | ρ | 95 % CI |
|---|---|---|
| B1 predicted-label entropy ("classify then count") | **0.976** | 0.964 – 0.983 |
| B2 dispersion | 0.911 | 0.877 – 0.931 |
| kNN-graph modularity | 0.815 | 0.748 – 0.865 |
| total H0 persistence | 0.384 | 0.234 – 0.508 |
| H0 persistence entropy | −0.319 | −0.453 – −0.171 |
| H1 persistence entropy | −0.442 | −0.567 – −0.310 |

## Q2 — 5-fold CV R² for true entropy
| Model | mean R² |
|---|---|
| B1 | 0.9753 |
| B1 + B2 | 0.9763 |
| B1 + B2 + topology (4 descriptors) | 0.9783 |
| topology only | 0.8709 |

Adding topology raises R² by 0.002, smaller than the fold-to-fold spread of either model (B1+B2 folds 0.969–0.983; with topology 0.966–0.987). **Topology adds no practically meaningful information beyond classify-then-count plus dispersion.**

## Q3 — Split-half reliability (ρ between two disjoint halves of each bag)
pred-entropy 0.970, dispersion 0.963, H0 entropy 0.964, H1 entropy 0.933, total persistence 0.985, graph modularity 0.823. Reliability is high, but see Q4 for what the persistence descriptors are reliably measuring.

## Q4 — Bag-size confound (ρ with n ∈ {100, 300} within each k)
- H0 entropy, H1 entropy and total persistence: **ρ = 0.866 at every k**, the maximum Spearman attainable with a two-level variable and equal groups. These descriptors separate 100-cell from 300-cell bags perfectly at every k.
- Graph modularity: 0.38–0.65. Dispersion: −0.32 to 0.11. Predicted-label entropy: −0.07 to 0.16.

## Conclusion
1. On these embeddings, the persistent-homology descriptors are dominated by cell count. Their pooled correlation with diversity is weak and partly reversed (negative for H0/H1 entropy) because size swamps composition.
2. "Classify then count" tracks bag diversity almost perfectly (ρ 0.976) and topology adds nothing measurable to it. This is a **negative result for the topology branch** as a diversity measure in this setting.
3. The baseline is favoured by design: the embeddings were trained to separate exactly these cell types, and the eligible types exclude the hard maturation classes (Amendment 1). A fairer test of topology would use bags whose diversity is *not* already captured by the label set (e.g. within-class morphological variation), and size-normalised persistence descriptors (fixed-n subsampling).
4. MCDS is not reported: its components include the size-confounded descriptors above and it has no validation target.

## 5. Repeat on ResNet-50 embeddings (same pre-registered design)
- Q1 ρ: pred-entropy 0.970, dispersion 0.888, graph modularity 0.738, total persistence 0.390, H1 entropy −0.408, H0 entropy −0.157.
- Q2 CV R²: B1 0.9544, B1+B2 0.9564, **B1+B2+topology 0.9743**, topology only 0.8745.
- Q4: H0/H1 entropy and total persistence again ρ = 0.866 with bag size (perfect separation).
- Reading: with these weaker embeddings (ResNet-50 val balanced accuracy 0.795 vs 0.856), classify-then-count is less accurate and topology adds **+0.018 R²**, against +0.002 for EfficientNet-B0. Topology may carry information the classifier's labels miss when the classifier is weaker. Paired per-fold gain (same 5 folds): ResNet-50 **+0.005, +0.035, +0.024, +0.008, +0.018 (5/5 positive)**; EfficientNet-B0 +0.005, −0.002, +0.004, +0.005, −0.001 (mixed). Topology therefore adds a small but consistent amount of diversity information when the classifier embedding is weaker, and essentially none when it is stronger. One seed, one dataset, raw (size-confounded) descriptors; five folds give limited evidence (5/5 same sign, one-sided sign-test p = 0.03).

**Update 2026-11-17 (9 embeddings, `scripts/summarize_layer08.py`):** the earlier reading, that topology helps mainly when the classifier is weaker, is **not supported**. ViT-S+GLA (val 0.845, about as accurate as EfficientNet-B0) gains +0.021 with 5/5 positive folds; EfficientNet-B0 gains only +0.001 to +0.002 on all three seeds; ResNet-50 seeds 43/44 (val ~0.85) still gain +0.006 to +0.007 with 5/5 folds. The gain depends on the embedding architecture (EfficientNet ≈ none; ResNet small; ViT larger), not on classification accuracy, and it survives fixing bag size. It stays small in absolute terms (≤ 0.026 R² on top of ≥ 0.93).

| Embedding (run) | Val bal. acc | CV R² classify-then-count + dispersion | + topology | Gain (folds positive) | Gain, fixed n = 100 |
|---|---|---|---|---|---|
| EfficientNet-B0 s42 | 0.856 | 0.976 | 0.978 | +0.002 (3/5) | +0.003 |
| EfficientNet-B0 s43 | 0.855 | 0.955 | 0.956 | +0.001 (3/5) | +0.005 |
| EfficientNet-B0 s44 | 0.828 | 0.973 | 0.975 | +0.002 (4/5) | +0.004 |
| ResNet-50 s42 | 0.795 | 0.956 | 0.974 | +0.018 (5/5) | +0.019 |
| ResNet-50 s43 | 0.852 | 0.969 | 0.975 | +0.007 (5/5) | +0.007 |
| ResNet-50 s44 | 0.849 | 0.978 | 0.984 | +0.006 (5/5) | +0.008 |
| ViT-S s42 | 0.789 | 0.932 | 0.955 | +0.022 (5/5) | +0.022 |
| ViT-S + GLA s42 | 0.845 | 0.959 | 0.981 | +0.021 (5/5) | +0.026 |
| ViT-S + GLA + SupCon s42 | 0.844 | 0.973 | 0.985 | +0.012 (5/5) | +0.014 |


## 6. EXPLORATORY POST-HOC: fixed bag size (n = 100), EfficientNet-B0 (`c92916b`, not pre-registered)
Every bag subsampled to 100 cells before any descriptor is computed.
- Residual ρ with original bag size: all |ρ| ≤ 0.05, so the size confound is removed.
- Q1 ρ with true entropy: H1 entropy **−0.886**, total persistence **0.760**, H0 entropy −0.660, graph modularity 0.844 (pred-entropy 0.976, dispersion 0.908).
- Q2 CV R²: B1 0.9749, B1+B2 0.9759, B1+B2+topology 0.9789, topology only **0.9004** (0.871 without size control).
- Reading: once size is controlled, persistence descriptors do track composition strongly. More diverse bags have lower H1 persistence entropy and higher total H0 persistence. They remain almost entirely redundant with classify-then-count on these embeddings. Any future topology use must fix or regress out the cell count.
- Same analysis on **ResNet-50** embeddings: residual |ρ| with original size ≤ 0.07; total persistence ρ 0.788, graph modularity 0.796, H1 entropy 95 % CI [−0.850, −0.726]. CV R²: B1 0.9513, B1+B2 0.9543, **B1+B2+topology 0.9737 (+0.019)**, topology only 0.8711. The ResNet-50 gain survives size control, so it is not a cell-count artefact.

## Next (not done)
Seeds 43/44 embeddings (does the gain track classifier strength?); within-class variation bags; cross-dataset repeat once a second partition-isolated dataset exists.
