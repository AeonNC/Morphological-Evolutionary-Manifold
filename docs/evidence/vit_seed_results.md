# ViT-S and ViT-S+GLA seeds 43/44 — result (pre-registered DECISIONS 2026-11-21; reruns per DECISIONS 2026-11-29)

Research Use Only. Validation only; no test image read. Frozen training code `39199d4`. Raw table: `vit_seeds/seed_table_val.json`.

## Reported values (every run has val_metrics.json + best checkpoint on Drive)
| Model (MLL23, val balanced accuracy) | s42 | s43 | s44 | mean ± SD |
|---|---|---|---|---|
| EfficientNet-B0 | 0.856 | 0.855 | 0.828 | **0.846 ± 0.016** |
| ResNet-50 | 0.795 | 0.852 | 0.849 | 0.832 ± 0.032 |
| ViT-S/16 | 0.789 | 0.832 | 0.803 † | 0.808 ± 0.022 |
| ViT-S/16 + GLA | 0.845 | 0.819 † | 0.860 † | 0.841 ± 0.021 |

† Rerun on 2026-12-02 (Colab T4, `queue_resume_gpu.sh`), because the 27 Nov artefacts never reached Drive. ViT-S s43 is the original 27 Nov run (artefacts survived).

## First runs (27 Nov; values read from the live log, artefacts lost) — kept for transparency
| Run | 27 Nov (live log) | 2 Dec rerun | Same seed, same code: difference |
|---|---|---|---|
| ViT-S+GLA s43 | 0.792 | 0.819 | +0.027 |
| ViT-S s44 | 0.842 | 0.803 | −0.039 |
| ViT-S+GLA s44 | 0.821 | 0.860 | +0.039 |

GPU training here is not bit-deterministic (cuDNN autotuning, AMP, non-deterministic kernels), so identical seeds gave results up to 0.039 apart. **Run-to-run variation at a fixed seed is therefore as large as seed-to-seed variation**, and both are as large as most architecture differences on this split.

## Readings
- **Selection unchanged.** No ViT 3-seed mean exceeds EfficientNet-B0 (0.846) by more than 0.005 (pre-registered clause not triggered; the closest is ViT-S+GLA at 0.841).
- **GLA effect: inconclusive.** Same-seed GLA − ViT-S on the reported runs: s42 +0.056, s43 −0.013, s44 +0.057 (mean +0.033). Two of three seeds favour GLA, but with fixed-seed run-to-run noise up to 0.039 this is not a reliable estimate. The earlier single-seed claim (+0.056 [0.036, 0.082], a bootstrap over images only) is not supported as stated, and the interim statement of 27 Nov ("no effect, mean −0.002", based on the live-log values) is also superseded. Report: "a possible GLA benefit (+0.033 mean over 3 seeds) that is within training noise".
- SupCon (seed 42 only) should be read against a GLA range of 0.819–0.860.
