# Stage 5 Report: Representation Learning (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_4_REPORT.md`, `docs/HANDOFF.md` (Stage 4 baseline: 436 passed / 1 skipped / 0 failed / 0 collection errors, `torch`/`ultralytics`/`torchvision` installed CPU-only; Stage 4's explicit warning that torch-gated representation/backbone/SupCon tests had the same "never actually executed" shadow-coverage risk already found twice, in Stage 3's stain package and Stage 4's detector).
- `src/mem/models/` in full: `backbones.py` (330 lines), `attention.py` (182 lines), `heads.py` (106 lines), `wrapper.py` (154 lines), `freezing.py` (121 lines).
- `src/mem/losses/supcon.py` (246 lines, `SupConLoss` + `MultiTaskLoss`).
- `src/mem/training/` in full: `trainer.py` (`Trainer`/`TrainerConfig`), `checkpointing.py` (`CheckpointManager`, already had a correct, hash-verified, fail-closed `.load()`), `device.py` (`detect_device_capabilities`, `gpu_readiness_preflight` — already correct and complete), `seed.py`, `logging.py`.
- `src/mem/embeddings/` in full: `schema.py`, `extract.py`, `storage.py`, `calibration.py`.
- `src/mem/evaluation/calibration.py` (the real `TemperatureScaler`/`CalibrationFitGuard`, validation-only fit-guarded).
- `src/mem/data/label_schema.py` (`TaskConfig`/`LabelSchema`, already supports a `multilabel` task type).
- Every existing representation-related test file (`test_backbones.py`, `test_optional_backbones.py`, `test_global_local_attention.py`, `test_supcon.py`, `test_backbone_freezing.py`, `test_stage4a_cpu_pipeline.py`, `test_calibration.py`, `test_device_policy.py`, `test_reproducibility.py`) to determine what was and was not actually exercised before changing anything — the same method used to find the Stage 3/4 shadow-coverage bugs.
- `grep -rln "embeddings.calibration\|evaluation.calibration"` and `grep -rln "WBCAtt\|wbcatt"` across `src/`/`tests/`/`scripts/` to find every real caller before touching shared code.

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| **Real bug found and fixed: ViT patch-token → GLA integration had never executed and was broken.** Added `_split_tokens()` that strips `self._model.num_prefix_tokens` leading special tokens (CLS, and register tokens if the timm variant has them) from the patch-token sequence, and projects *both* the CLS/global feature and the local patch tokens through the same `self._projection` linear layer so they share `embedding_dim`. | `src/mem/models/backbones.py` (`ViTSmallBackbone`) | Manually constructing `MEMRepresentationModel(backbone_name="vit_small", use_gla=True)` and calling it raised `ValueError: Embedding dim mismatch: expected 64, got 384` — `patch_features` was the raw, unprojected 384-dim timm output while `GlobalLocalAttention` expects `embedding_dim`-sized tensors. Grepping every existing test confirmed **zero** test anywhere in the repository's history had ever constructed a ViT backbone with `use_gla=True` and called `.forward()` — `test_optional_backbones.py::test_vit_small_wrapper` checked only `model_metadata()`; `test_stage4a_cpu_pipeline.py` and every other wrapper test hardcoded `use_gla=False`. This is the exact "ViT patch-token to GLA path must execute before claiming integration" risk the contract names, confirmed true for the third time this project (after Stage 3's stain package and Stage 4's detector). |
| Fixed `MEMOutput.metadata["gla_used"]` to be `self.use_gla and patch_feat is not None` instead of just `patch_feat is not None` | `src/mem/models/wrapper.py` | Found while writing the new ViT+GLA test: the old expression reported `gla_used: True` even when `use_gla=False`, because a ViT backbone always produces patch tokens regardless of whether GLA is enabled to consume them. |
| **Real fabrication found and fixed:** `embeddings/calibration.py` held a second, independent `TemperatureScaler` whose `fit()` ignored its `logits`/`labels` arguments and hardcoded `self.temperature = torch.tensor(1.2)` ("Simplified: just a mock fit"), plus `EmbeddingCalibrator.generate_embeddings()` returning `np.random.randn(100, 128)` ("MOCK: Returns random embeddings for smoke run"). Collapsed the module to a one-line re-export of the real, validation-only-fit-guarded `mem.evaluation.calibration.TemperatureScaler`; deleted `EmbeddingCalibrator` entirely (real embedding generation already exists correctly in `EmbeddingExtractor`). | `src/mem/embeddings/calibration.py` | Exactly the contract's CALIBRATION-section risk ("never present in-sample calibration quality as held-out") and the general fake-result-fallback prohibition (rule 13), found as *existing* code, not introduced by this stage. `scripts/run_research_results.py`'s one caller (`from mem.embeddings.calibration import EmbeddingCalibrator`) now raises `ImportError` — intentional fail-closed behavior; that script was already broken by the Stage 3 `run_qc()` signature change, so this is one more documented, not newly introduced, break. |
| Wired `Trainer.__init__` onto the already-correct, already-complete `detect_device_capabilities()` instead of hardcoding `torch.device("cpu")`/`amp_enabled=False` unconditionally | `src/mem/training/trainer.py` | `device.py`'s device-aware AMP policy module existed, was correct, and was never called by `Trainer` — a `TrainerConfig.device="cuda"` request was silently ignored with no warning. Now: CUDA is used if actually available; a `"cuda"` request on a CPU-only machine falls back to CPU with an explicit warning recorded in `device_capabilities.warnings`, not silently dropped. |
| Added `TrainerConfig.accumulation_steps` (default 1, validated `>= 1`); rewrote `train_epoch` to backward-accumulate `loss / accumulation_steps` across a group of micro-batches and step the optimizer either when a full group completes *or* at the last batch of the epoch (whichever comes first) | `src/mem/training/trainer.py` | Contract requires "AdamW, scheduler, clipping, accumulation" and "correct handling of the final partial accumulation batch." Previously there was no accumulation at all (`optimizer.step()` every single batch) — a non-divisible trailing group (e.g. 9 batches with `accumulation_steps=4` leaves 1 leftover) would previously be a non-issue only because there was no grouping to begin with; the new logic was specifically verified to still call `optimizer.step()` on that trailing group rather than losing its gradient. |
| Added `Trainer.resume_from_checkpoint()` calling the existing `CheckpointManager.load()` (hash-verified, fail-closed) and restoring `epochs_completed`/`best_epoch`/`best_val_loss`; changed `train()` to start its loop at `self.epochs_completed` instead of always `0` | `src/mem/training/trainer.py` | Stage 1 flagged "Trainer calls `CheckpointManager.save()` but never `.load()`" as a known issue. `CheckpointManager.load()` itself was already correct; `Trainer` simply never called it and had no way to continue a previous run's epoch count. Verified manually: training 2 epochs, resuming into a fresh `Trainer` configured for 4 epochs, continues from epoch 2 rather than restarting at 0. |
| Wrapped the model forward call in `_compute_loss` with `torch.autocast(device_type=self.device.type, enabled=self.amp_enabled)` | `src/mem/training/trainer.py` | Completes the "device-aware precision policy" requirement structurally; `amp_enabled` can only be True when CUDA is actually available (per `detect_device_capabilities`), so this is a no-op on every CPU-only environment this stage ran in — recorded as **structurally implemented, not GPU-executed** (no GPU was available to test the enabled path). |
| Added `EmbeddingRecord.schema_version` (default 1) and `EmbeddingRecord.from_dict()` enforcing it via the existing `mem.governance.schema_versioning.check_schema_version` | `src/mem/embeddings/schema.py` | Continues the schema-versioning pattern Stage 1/2 applied to `RunManifest`/`SplitLock`/`ManifestRecord`; `EmbeddingRecord` was the one major persisted contract still missing it. |
| Added a `storage_manifest.json` (per-run record-ID sequence + SHA-256 of both the NPZ and the metadata JSONL) written by `save_embeddings`; `load_embeddings` now verifies both hashes against the manifest by default (`verify_integrity=True`) and fails closed if either file was modified after saving, with an explicit opt-out for callers that accept the risk | `src/mem/embeddings/storage.py` | Contract's VALIDATION section requires "embedding save/load row alignment and tampering tests" — no such protection or test existed; `load_embeddings` would previously return silently-corrupted or edited data with no detection. |
| Documented the single/multi-view contract directly in `SupConLoss`'s docstring (no code change — the existing flat `[B, D]`/`[B]` API already supports multi-view by having the caller concatenate views before calling, with same-label views becoming each other's positives) | `src/mem/losses/supcon.py` | Contract requires a "clear single-view versus multi-view contract"; the behavior was already correct but undocumented. |
| 28 new tests: ViT+GLA end-to-end forward/gradient/shape (5), ResNet/EfficientNet real forward execution (2, previously metadata-only), SupCon independent-float64-reference equivalence + random-feature non-negativity (3), trainer accumulation incl. non-divisible trailing group (3), trainer resume incl. tampered-checkpoint rejection (3), trainer device-policy CPU/CUDA-fallback (2), embedding schema-version round-trip/rejection (4), embedding storage row-alignment/manifest/tampering (6) | `tests/unit/test_stage5_representation.py` (new file) | Directly implements the contract's Stage 5 TESTS/VALIDATION/ACCEPTANCE requirements. |

**Verified correct, not changed:** `SupConLoss`'s masked-logsumexp math — cross-checked against an independent float64 numpy reimplementation (`tests/unit/test_stage5_representation.py::TestSupConReferenceEquivalence`) to within `1e-7`–`1e-9`, and stress-tested with 50 trials of genuinely random (not hand-picked well-grouped) features with zero negative-loss occurrences; the contract's generic "a standard negative-log-positive-probability loss should not go negative" warning describes a risk category that does **not** apply to this codebase's actual implementation. `MultiTaskHeads`/`LabelSchema` already support independent per-task heads and a `multilabel` task type — the contract's "do not collapse the eleven WBCAtt attributes into one invented label" risk is already structurally avoided at the model-architecture level (the actual per-dataset label construction remains Stage 2's deferred, unimplemented `load_labels()` — unrelated to and unaffected by this stage). `CheckpointManager.save()`/`.load()` (hash-verified, fail-closed) — already correct; `Trainer` simply didn't call `.load()`, which is what this stage fixed. `evaluation/calibration.py`'s real `TemperatureScaler`/`CalibrationFitGuard` — already correct, validation-only-fit-guarded, and distinct from the preprocessing `FitGuard` (no inappropriate reuse found).

**Not changed:** per-dataset label mapping (`adapters.py::load_labels()` still returns `{}` — Stage 2's deferred scope, unrelated to representation learning); `backbones.py`'s `ResNetBackbone`/`EfficientNetBackbone` architecture itself (only added tests that execute the existing, already-correct code); `freezing.py` (already tested by `test_backbone_freezing.py`, not touched); `scripts/run_research_results.py` (still broken from Stage 3, now broken a second, documented way by the calibration fix); `topology/`, `anomaly/`, `knowledge_graph/`, `app/`.

## 3. Commands actually executed (in order)

```
git log --oneline -5
git status --short
python -c "import torch; print(torch.__version__)"                    # 2.15.0+cpu (from Stage 4)
PYTHONPATH=src python -m pytest -q                                      # baseline: 436 passed, 1 skipped
python -c "import timm"                                                 # ModuleNotFoundError (timm declared, not yet installed)
pip install --quiet timm                                                # 1.0.31
PYTHONPATH=src python -m pytest -q                                      # 435 passed, 2 skipped (test_backbone_dependency_failures now
                                                                          # legitimately skips: "timm is installed" / "torchvision is installed")
PYTHONPATH=src python -c "from mem.models.wrapper import MEMRepresentationModel; import torch
m = MEMRepresentationModel(backbone_name='vit_small', embedding_dim=64, use_gla=True, pretrained=False)
m(torch.randn(2,3,224,224))"                                             # ValueError: Embedding dim mismatch: expected 64, got 384 (confirms the bug)
# edited backbones.py: _split_tokens(), projected patch tokens, excluded CLS via num_prefix_tokens
PYTHONPATH=src python -c "<same reproduction>"                          # now succeeds; local_features (2,196,64); backward() succeeds
PYTHONPATH=src python -m pytest -q                                      # 435 passed, 2 skipped (no regression)
grep -rn "embeddings.calibration|evaluation.calibration" src tests scripts
# confirmed scripts/run_research_results.py is the only EmbeddingCalibrator caller; rewrote embeddings/calibration.py as a re-export
PYTHONPATH=src python -m pytest tests/unit/test_calibration.py -q       # 6 passed
PYTHONPATH=src python -c "from mem.embeddings.calibration import EmbeddingCalibrator"  # ImportError (confirms the mock is gone)
# edited trainer.py: device policy wiring, accumulation_steps, resume_from_checkpoint, autocast
PYTHONPATH=src python -c "<manual accumulation/resume/device-fallback smoke script>"   # all three behaviors verified by hand before writing tests
# edited embeddings/schema.py (schema_version) and embeddings/storage.py (manifest + integrity check)
PYTHONPATH=src python -m pytest -q                                      # 435 passed, 2 skipped (no regression)
# wrote tests/unit/test_stage5_representation.py
PYTHONPATH=src python -m pytest tests/unit/test_stage5_representation.py -q   # 1 failed (test_vit_no_gla_still_works) — a real wrapper.py bug, not a bad test
# fixed wrapper.py's gla_used metadata expression
PYTHONPATH=src python -m pytest tests/unit/test_stage5_representation.py -q   # 26 passed
# added ResNet/EfficientNet real-forward tests
PYTHONPATH=src python -m pytest -q                                      # final: 463 passed, 2 skipped, 0 failed, 0 errors
PYTHONPATH=src python -m mem.cli --help                                 # exit 0
find . -iname "*.pt" -not -path "./.git/*"                              # empty — confirms no weight files were downloaded this stage
find ~/.cache/torch -iname "*vit*" ; find ~/.cache/huggingface -iname "*vit*"  # both "No such file or directory" — confirms no pretrained weights cached
```

## 4. Test results

- **Final full suite: 463 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 4 baseline was 436/1/0/0; the 2 skips are both legitimate dependency-absent-path tests in `test_backbone_dependency_failures.py`, now skipping instead of running because `timm` was installed this stage.)
- **+28 new tests**, all passing, in `tests/unit/test_stage5_representation.py` (listed in section 2's table).
- **No real dataset was acquired or read.** Every test uses synthetic `torch.randn(...)` tensors or `SyntheticCellDataset`.
- **No real pretrained weights were downloaded.** Every backbone test (TinyCNN, ResNet, EfficientNet, ViT) that this stage added uses `pretrained=False`; confirmed via `find` on both the repo tree and the local torch/huggingface cache directories (neither exists — nothing was ever downloaded).
- **Not executed:** any real fine-tuning or training run against real microscopy data; the CUDA/AMP-enabled branch of the device policy and autocast wiring (no GPU available in this environment — structurally implemented, never actually run on a GPU).

## 5. Evidence artifact locations

- `docs/stages/STAGE_5_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 5 sections.
- `tests/unit/test_stage5_representation.py` — the new tests are the evidence; no separate run-manifest artifact was produced (representation training has no wired CLI entry point yet).
- `git status --short` shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **Per-dataset label mapping remains unimplemented** (Stage 2's deferred `load_labels()` returning `{}` for all 9 dataset roles) — unrelated to and unaffected by this stage's work on the representation model's architecture, which already supports arbitrary per-task multiclass/binary/multilabel schemas. Status: **IMPLEMENTED_UNVERIFIED** (unchanged from Stage 2).
2. **No real fine-tuning, pretraining, or evaluation against real microscopy data was performed or claimed.** Status: **REAL_DATA_VALIDATION_PENDING**.
3. **The CUDA/AMP-enabled code path (device selection, `GradScaler`, `torch.autocast(enabled=True)`) is structurally wired but has never executed**, because no GPU was available in this environment. This is disclosed explicitly rather than claimed as validated — it is the same category of risk this stage was asked to specifically avoid (an unexecuted path presented as integrated), applied honestly to the one case this stage genuinely could not resolve (no GPU hardware exists here to exercise it).
4. **`scripts/run_research_results.py` is now broken in two independently-documented ways** (Stage 3's `run_qc()` signature change, and this stage's calibration-mock removal) — both intentional, fail-closed consequences of removing real fabrications from code that script depended on, not regressions to be silently patched around. Rewiring that script onto the current real APIs is flagged, not done, as it needs the full pipeline (preprocessing → detection → representation → topology → anomaly) wired together, which is explicitly out of any single stage's scope.
5. **`weights_provenance.py`/`training_gate.py`/`selection_bias.py` (Stage 4) and `generate_audit_summary` (Stage 2) remain unwired into any CLI command**, unchanged from their respective stages — representation training does not currently call `training_gate.require_training_gate` either, since `Trainer` has no CLI-driven entry point yet.
6. **`EfficientNetBackbone`/`ResNetBackbone`'s real forward pass is now tested**, but only at `pretrained=False` with a single random input — no test exercises the `pretrained=True` code path (which would require a real weights download, explicitly prohibited). Status for the pretrained-weights dimension specifically: **NOT_STARTED** (by design, not an oversight).
7. **The "frozen pretrained backbone" option named in the contract's BACKBONES section is the existing `pretrained=True` flag on each backbone wrapper** — it is a real, functioning configuration path (verified via `model_metadata()`'s `pretrained` field across all three torchvision/timm backbones) but, per the same download prohibition, was never exercised end-to-end with actual downloaded weights this stage.

## 7. Stage status

**Representation-learning architecture (backbones, GLA, SupCon, trainer accumulation/resume/device-policy, embedding schema/storage integrity): SYNTHETIC_VALIDATED.**
**SupCon loss mathematical correctness: SCIENTIFICALLY_EVALUATED** (verified against an independent reference implementation, not just self-consistent with its own code).
**CUDA/AMP execution path: IMPLEMENTED_UNVERIFIED** (no GPU hardware available to execute it).
**Real-data pretraining/fine-tuning/evaluation: REAL_DATA_VALIDATION_PENDING.**
**Per-dataset label mapping: IMPLEMENTED_UNVERIFIED** (unchanged, Stage 2's scope).

No fabricated test results, metrics, training runs, or GPU availability. Two real pre-existing defects were found and disclosed in full rather than quietly patched: the never-executed, broken ViT→GLA integration, and the hardcoded-fake `embeddings/calibration.py` duplicate.

## 8. Next-stage prerequisites

For Stage 6 (population-level morphology/topology analysis) to build on this cleanly:

1. `EmbeddingExtractor`/`EmbeddingStorage`/`EmbeddingRecord` are stable, schema-versioned, and integrity-checked on load — Stage 6's population-analysis code can consume saved embedding runs directly rather than re-implementing provenance or row-alignment checks.
2. The real, working `MEMRepresentationModel(backbone_name="vit_small", use_gla=True)` path is now available for Stage 6 to actually generate embeddings from (previously this would have raised `ValueError` the first time anyone tried it with real patch-token attention).
3. Patient/sample-level embedding aggregation (the contract's "a patient/sample is a SET of vectors — do not average and discard heterogeneity" requirement) has **not yet been built anywhere** — `EmbeddingStorage` persists per-cell records only; Stage 6 is the first stage that needs to group them by patient/slide/sample without prematurely collapsing to a mean, and should build that grouping logic fresh rather than assuming it exists.
4. `scripts/run_research_results.py`'s two broken call sites (items 4 in section 6 above) are not Stage 6 prerequisites, but should be fixed before anyone relies on that script's output for any stage's reporting.
