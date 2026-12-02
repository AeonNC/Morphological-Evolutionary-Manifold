# ViT-S and ViT-S+GLA seeds 43/44 — result (pre-registered DECISIONS 2026-11-21)

Research Use Only. Colab T4, 2026-11-27 15:34–17:41 UTC; training code frozen at `39199d4`, queue `scripts/queue_vit_seeds.sh` (606b419). Validation only; no test image read. Raw table: `vit_seeds/seed_table_val.json`.

| Model (MLL23, val balanced accuracy) | s42 | s43 | s44 | mean ± SD |
|---|---|---|---|---|
| EfficientNet-B0 | 0.856 | 0.855 | 0.828 | **0.846 ± 0.016** |
| ResNet-50 | 0.795 | 0.852 | 0.849 | 0.832 ± 0.032 |
| ViT-S/16 | 0.789 | 0.832 | 0.842 | 0.821 ± 0.028 |
| ViT-S/16 + GLA | 0.845 | 0.792 | 0.821 | 0.819 ± 0.027 |

Readings (pre-registered rule and direct consequences):
- **Selection unchanged.** No ViT 3-seed mean exceeds EfficientNet-B0 (0.846) by more than 0.005, so the pre-registered limitation clause is not triggered. EfficientNet-B0 also has the highest mean and the smallest SD.
- **The GLA gain does not replicate across seeds.** Same-seed GLA − ViT-S: s42 +0.056, s43 −0.040, s44 −0.021; mean −0.002. The seed-42 paired bootstrap (+0.056 [0.036, 0.082]) captured image-sampling uncertainty only, not training-seed variation. The claim "GLA adds +0.056 to ViT-S" is withdrawn; GLA shows no detectable effect at this training budget.
- Seed spread reaches 0.053 (ViT-S+GLA) and 0.057 (ResNet-50); every 3-seed mean lies within 0.027 of every other. Architecture differences on this split are not distinguishable from seed variation except that EfficientNet-B0 is consistently at or near the top.
- SupCon (seed 42 only) was not part of this pre-registration; its single-seed value (0.844) should be read against a GLA seed range of 0.792–0.845.
