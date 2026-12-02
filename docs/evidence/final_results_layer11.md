# Final results (copied from MyDrive/MEM/runs/layer11/final_results.md, generated 2026-11-17 17:53 UTC by scripts/post_finalize.py)

Research Use Only. Internal image-level test split of MLL23 (no patient ids); not external validation, not clinical performance.

Selection rule: highest mean val balanced accuracy over available seeds; ties within 0.005 -> simpler. **Chosen: efficientnet_b0** (tied within 0.005: ['efficientnet_b0', 'vit_small_gla', 'vit_small_gla_supcon']). Selection read only val_metrics.json (`uses_test_data: false`) and was recorded before any test access.

## Validation balanced accuracy across seeds

| Configuration | Seeds | Values | Mean | SD |
|---|---|---|---|---|
| resnet50 | 3 | 0.795, 0.852, 0.849 | 0.832 | 0.032 |
| efficientnet_b0 | 3 | 0.856, 0.855, 0.828 | 0.846 | 0.016 |
| vit_small | 1 | 0.789 | 0.789 | n/a (1 seed) |
| vit_small_gla | 1 | 0.845 | 0.845 | n/a (1 seed) |
| vit_small_gla_supcon | 1 | 0.844 | 0.844 | n/a (1 seed) |

## Locked internal test (seed-42 runs, evaluated once; 95% image-level bootstrap CI)

| Configuration | n | Balanced acc. | Accuracy | Macro-F1 | ECE uncal -> cal |
|---|---|---|---|---|---|
| resnet50 | 6252 | 0.800 [0.783, 0.816] | 0.934 [0.928, 0.940] | 0.814 [0.798, 0.829] | 0.020 -> 0.008 |
| **efficientnet_b0 (selected)** | 6252 | **0.836 [0.821, 0.850]** | 0.945 [0.939, 0.950] | 0.834 [0.821, 0.847] | 0.015 -> 0.009 |
| vit_small | 6252 | 0.796 [0.779, 0.811] | 0.932 [0.926, 0.938] | 0.806 [0.792, 0.820] | 0.020 -> 0.005 |
| vit_small_gla | 6252 | 0.817 [0.802, 0.832] | 0.945 [0.940, 0.950] | 0.826 [0.810, 0.839] | 0.028 -> 0.011 |
| vit_small_gla_supcon | 6252 | 0.818 [0.802, 0.834] | 0.947 [0.942, 0.952] | 0.830 [0.815, 0.844] | 0.027 -> 0.013 |

## Review assistant (mll23_efficientnet_b0_s42)

Policy chosen on val calib_fit: {'min_top1_prob': 0.97, 'min_margin': 0.0}.

- Val held-out half: review 22.8%, error among confident 0.66%, errors routed to review 91.2%.
- Locked test (policy fixed beforehand): review 22.7%, error among confident 0.54%, errors routed to review 92.5%, overall accuracy 0.945.
- Unfamiliar-appearance cut-off (val 1st percentile): 0.912.

## Layer 09 v2 — rare-cell screening with target-excluded features (val, AUROC)

EfficientNet-B0 trained without myeloblast / atypical promyelocyte / hairy cell (`mll23_efficientnet_b0_excl_targets_s42`, val bal-acc 0.833 on the 15 remaining classes).

| Target | Label-free ImageNet (best) | Target-excluded EffNet: kNN-5 / Mahalanobis / Deep SVDD | Trained with targets (best, upper reference) |
|---|---|---|---|
| Myeloblast | 0.662 | 0.850 / 0.719 / 0.666 | 0.990 |
| Atypical promyelocyte | 0.603 | 0.924 / 0.723 / 0.637 | 0.9995 |
| Hairy cell | 0.637 | 0.691 / 0.632 / 0.548 | 0.998 |

At the 1 %-FPR operating point, target-excluded kNN-5 still raised an alert in ~94 % of 10,000-cell bags with prevalence 0, so bag-level screening remains limited by false-alert rate.
