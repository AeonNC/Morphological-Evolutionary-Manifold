# Stain-normalisation ablation (objective 1) — results (Research Use Only)

Protocol: `docs/DECISIONS.md` 2026-11-18 16:45 UTC (pre-registered). Validation only; no test access. Frozen training code 39199d4, EfficientNet-B0, identical recipe; only the cached pixels differ. Run outputs: `MyDrive/MEM/runs/layer06_stain/`.

| Arm (seed 42) | Val balanced acc. | Val accuracy | Val macro-F1 | n | Normalised / kept raw | Label |
|---|---|---|---|---|---|---|
| Raw (Layer 05 baseline) | 0.856 | 0.943 | 0.866 | 6,251 | — | Fact |
| Reinhard (fitted on 500 train images) | 0.850 | 0.943 | 0.858 | 6,251 | 35,369 / 0 | Fact |
| Macenko | not run (Colab runtime limit) | | | | | — |

- Reinhard − raw: −0.006 balanced accuracy, smaller than the raw seed range (0.028). **Pre-registered reading: no detectable effect.** Fact (single seed).
- Training: best epoch 5, early stop after epoch 9 (val loss 0.196 at best).
- Interpretation (inference): on MLL23, a single-laboratory dataset with fairly uniform staining, stain normalisation is not expected to help much. Its value would show in cross-site evaluation, which this ablation does not test.
- Limitations: one seed; Macenko pending; same-source validation only.
