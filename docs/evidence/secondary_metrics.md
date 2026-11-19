# Secondary metrics from saved outputs (exploratory; Research Use Only)

Protocol: `docs/DECISIONS.md` 2026-11-19 14:00 UTC (specified before computing). Raw: `MyDrive/MEM/runs/layer11/secondary_metrics/secondary_metrics.json`.
Computed from arrays saved during the single test access and from val dumps; no model run, no new test read. **Consistency check:** the all-class balanced accuracies recomputed here equal the reported ones (e.g. EfficientNet-B0 test 0.836, val 0.856; C-NMC 0.751). Fact.

## A. MLL23 balanced accuracy over classes with ≥ 30 images (16 of 18; dropped: reactive lymphocyte, neoplastic lymphocyte)
| Model (s42) | Val all 18 | Val ≥ 30 [95 % CI] | Test all 18 | Test ≥ 30 [95 % CI] |
|---|---|---|---|---|
| ResNet-50 | 0.795 | 0.860 [0.846, 0.873] | 0.800 | 0.870 [0.856, 0.883] |
| **EfficientNet-B0 (selected)** | 0.856 | 0.892 [0.880, 0.904] | 0.836 | **0.894 [0.882, 0.907]** |
| ViT-S | 0.789 | 0.850 [0.837, 0.863] | 0.796 | 0.858 [0.844, 0.871] |
| ViT-S + GLA | 0.845 | 0.894 [0.882, 0.907] | 0.817 | 0.887 [0.874, 0.899] |
| ViT-S + GLA + SupCon | 0.844 | 0.895 [0.882, 0.907] | 0.818 | 0.884 [0.870, 0.897] |

Reading: the two smallest classes lower all-class balanced accuracy by 0.06–0.07; on the ≥ 30 classes the selected model's val and test agree (0.892 vs 0.894). Fact.

## EfficientNet-B0 per-class recall (locked test)
| Class | n | Recall | | Class | n | Recall |
|---|---|---|---|---|---|---|
| plasma cell | 249 | 1.000 | | lymphocyte | 830 | 0.920 |
| hairy cell | 490 | 0.994 | | promyelocyte | 112 | 0.911 |
| eosinophil | 368 | 0.986 | | smudge cell | 149 | 0.899 |
| normoblast | 312 | 0.984 | | large granular lymphocyte | 278 | 0.845 |
| myeloblast | 1,291 | 0.980 | | neoplastic lymphocyte | 27 | 0.741 |
| segmented neutrophil | 1,076 | 0.974 | | myelocyte | 113 | 0.690 |
| atypical promyelocyte | 305 | 0.967 | | band neutrophil | 104 | 0.683 |
| monocyte | 377 | 0.950 | | metamyelocyte | 73 | 0.589 |
| basophil | 93 | 0.935 | | reactive lymphocyte | 5 | 0.000 |

## B. C-NMC 13B, held-out fold 2 (3,459 cells, 31 patients), cell level
Weighted F1 0.818; macro-F1 0.777; F1 ALL 0.888, normal (hem) 0.667; balanced accuracy 0.751; cell AUROC 0.849. Challenge papers report cell-level weighted F1 on the official test set (for example 88.91 %, Prellberg & Kramer 2019); a different split, so **not directly comparable**.
