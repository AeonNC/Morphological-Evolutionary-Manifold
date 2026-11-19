# Stain-normalisation ablation (objective 1) — results (Research Use Only)

Protocol: `docs/DECISIONS.md` 2026-11-18 16:45 UTC (pre-registered). Validation only; no test access. Frozen training code 39199d4, EfficientNet-B0, identical recipe; only the cached pixels differ. Run outputs: `MyDrive/MEM/runs/layer06_stain/`.

| Arm (seed 42) | Val balanced acc. | Val accuracy | Val macro-F1 | n | Normalised / kept raw | Label |
|---|---|---|---|---|---|---|
| Raw (Layer 05 baseline) | 0.856 | 0.943 | 0.866 | 6,251 | — | Fact |
| Reinhard (fitted on 500 train images) | 0.850 | 0.943 | 0.858 | 6,251 | 35,369 / 0 | Fact |
| Macenko (per-image stain vectors; fitted on 500 train images) | 0.859 | 0.940 | 0.857 | 6,251 | 35,369 / 0 | Fact |
| Reinhard, seed 43 | 0.839 | 0.942 | 0.836 | 6,251 | same cache | Fact |
| Reinhard, seed 44 | 0.843 | 0.943 | 0.845 | 6,251 | same cache | Fact |
| Macenko, seed 43 | 0.842 | 0.930 | 0.831 | 6,251 | same cache | Fact |
| Macenko, seed 44 | 0.827 | 0.931 | 0.835 | 6,251 | same cache | Fact |

**Three seeds (42/43/44), val balanced accuracy, mean ± sd:** raw 0.846 ± 0.016; Reinhard 0.844 ± 0.005; Macenko 0.843 ± 0.016.
Same-seed differences vs raw (raw s43 0.855, s44 0.828): Reinhard −0.006 / −0.016 / +0.015 (mean −0.002); Macenko +0.003 / −0.013 / −0.001 (mean −0.004). Every difference is inside the pre-registered 0.028 raw seed range. **Pre-registered reading: no detectable effect of either normalisation, on all three seeds.** Fact.
Seeds 43/44 run on Colab T4 on 2026-11-19 (10:14–11:17 UTC), frozen code 39199d4, same queue (`scripts/queue_stain_ablation.sh`). A seed-43 Reinhard attempt cut by the runtime limit on 2026-11-18 was renamed `zz_cut_…` on Drive and excluded.

- Reinhard − raw: −0.006 balanced accuracy, smaller than the raw seed range (0.028). **Pre-registered reading: no detectable effect.** Fact (single seed).
- Macenko − raw: +0.003 balanced accuracy, −0.009 macro-F1, both inside the seed range. **No detectable effect.** Fact (single seed).
- Training: both arms had their best epoch at 5 and stopped early after epoch 9 (best val loss: Reinhard 0.196, Macenko 0.210).
- Interpretation (inference): on MLL23, a single-laboratory dataset with fairly uniform staining, stain normalisation is not expected to help much. Its value would show in cross-site evaluation, which this ablation does not test.
- Limitations: three seeds per arm; same-source validation only; MGG is not H&E, so Macenko's two-stain model is an approximation.
- Macenko cache saved to `MyDrive/MEM/cache/macenko/` for reuse.
