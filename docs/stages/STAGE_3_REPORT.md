# Stage 3 Report: Preprocessing (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_2_REPORT.md`, `docs/HANDOFF.md` (Stage 2 baseline: 267 passed / 0 failed / 17 skipped / 0 collection errors; `preprocessing/stain/normalizer.py`'s eager `cv2` import flagged as Stage 3's own scope).
- `src/mem/preprocessing/` in full: `__init__.py`, `safe_load.py` (32 lines), `image_validation.py` (284 lines), `qc.py` (247 lines), `fit_guard.py` (210 lines), `stain.py` (343 lines), `augmentation.py` (289 lines), `pipeline.py` (52 lines), and the `stain/` subpackage (`__init__.py` + `normalizer.py`, 54 lines combined).
- Every importer of `mem.preprocessing.stain*` (`grep -rn`) across `src/` and `tests/`, to determine which implementation was actually reachable before changing anything.
- `scripts/run_research_results.py` (the one caller of `PreprocessingPipeline.run_qc()`), `src/mem/app/app.py` (the one other caller of `PreprocessingPipeline`), `tests/edge_cases/test_detection_robustness.py` (the one caller of `PreprocessingPipeline.process()`).
- `src/mem/governance/fail_closed.py`, `src/mem/utils/safety.py` (imported by `pipeline.py`/`safe_load.py`).
- `tests/unit/test_stain.py`, `tests/leakage/test_preprocessing_fit_guard.py`, `tests/redteam/test_preprocessing_redteam.py`, `tests/redteam/test_image_redteam.py`, `tests/unit/test_augmentation.py`, `tests/unit/test_qc.py`, `tests/unit/test_image_validation.py` (to confirm what API surface had to stay compatible before refactoring).

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| **Deleted** `src/mem/preprocessing/stain/__init__.py` and `.../normalizer.py` (the shadow package) | `src/mem/preprocessing/stain/` (removed) | Python resolves a same-named package ahead of a same-named module in the same parent, so `stain/` had always shadowed the real, complete `stain.py` implementation (`RawNormalizer`, `MacenkoNormalizer` with real SVD stain-vector estimation, `ReinhardNormalizer`, `AugmentationOnlyNormalizer`, `FitGuard` integration, `StainNormalizationResult`, `get_stain_normalizer` registry). The shadow package's two mock free functions (one labeled "Mock transformation for structural demonstration" in its own comment) were the only code that could ever run from `from mem.preprocessing.stain import ...` — and even that never actually executed, because its eager `import cv2` raised `ModuleNotFoundError` in every prior stage's cv2-absent environment, which `pytest.importorskip` guards silently converted to `SKIPPED`. Confirmed zero functionality in the shadow not already superseded by `stain.py` before deleting. |
| Rewrote `PreprocessingPipeline` (`__init__`, added `fit_reference`, rewrote `run_qc`, rewrote `process`) | `src/mem/preprocessing/pipeline.py` | (a) Removed the top-level `import cv2` and the import of the now-deleted mock module; `process()` now uses `get_stain_normalizer(stain_mode)` from the real `stain.py`. (b) `run_qc()` previously returned a hardcoded `[{"image": "smoke_1", "blur": 120.5, ...}]` — explicitly commented as a mock — which `scripts/run_research_results.py` consumed as if real. Rewrote it to take an explicit `image_paths` list and run genuine `perform_qc` over each one; a load failure is recorded as a QC failure entry, not fabricated as a pass. (c) `process()` now returns both the real `QCResult` and `StainNormalizationResult` in its metadata dict (plus `status`/`reason` derived from real QC flags), instead of discarding stain-normalization provenance. |
| Added `TOO_SMALL_RESOLUTION` QC flag (and added it to `qc_passed`'s critical-flag set); added module-level `qc_passed()` convenience function | `src/mem/preprocessing/qc.py` | The contract requires a "size" quality summary alongside blur/exposure/contrast/saturation/background — `QCResult` already recorded `width`/`height` but nothing flagged a too-small image as a QC failure. |
| Fixed `compute_saturation` to check channel count (`len(arr.shape) != 3`) *before* calling `cv2.cvtColor`, not only inside the `except ImportError` fallback | `src/mem/preprocessing/qc.py` | `cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)` raises `cv2.error` (not `ImportError`) for a non-3-channel (e.g. grayscale) array. With `cv2` absent in every prior stage's environment, this bug was unreachable (the `ImportError` fallback always fired first); installing `cv2` this stage (see below) made it reachable and it was caught by this stage's own new grayscale test. |
| Added `Augmenter.augment_view()`, `Augmenter._apply_all()` (factored out of `__call__`), `Augmenter._hash_image()`; fixed `get_metadata()` to compute real hashes; added `view_id` parameter to `derive_seed()` (default `0`, backward-compatible) | `src/mem/preprocessing/augmentation.py` | The contract requires a replayable per-sample/per-view seed derived from run seed + epoch + record ID + view ID + version, and real recorded parameters/hashes for provenance. `__call__` computed a `params` dict every call but discarded it, and `get_metadata()` returned a permanent stub (`parameters={}`, `input_hash=""`, `output_hash=""`) regardless of input — exactly empty placeholders masquerading as real metadata. `augment_view` builds a fresh, non-shared RNG from the derived seed (so replay does not depend on how many prior `__call__`s happened) and returns genuine hashes/parameters. |
| 18 new tests: augmentation determinism/replay/view-distinctness/non-mutation (7), stain reference-membership enforcement (3), normalization robustness — constant/tiny/not-fitted/failure-provenance/unknown-method (5), QC size/pixel/grayscale correctness (3) | `tests/unit/test_stage3_preprocessing.py` (new file) | Directly implements the contract's Stage 3 TESTS list. |

**Not changed:** `scripts/run_research_results.py` (its one call site, `pipeline.run_qc()`, now needs an explicit `image_paths` argument and will raise `TypeError` until updated — correct fail-closed behavior, flagged for whoever owns that script, not this stage's scope); `src/mem/preprocessing/safe_load.py` vs. `image_validation.py` duplication (both independently satisfy different parts of "safe RGB loading," not reconciled); `src/mem/app/app.py` (imports `PreprocessingPipeline` but never instantiates it — Stage 7 scope); `detection/yolo.py`'s eager `torch`/`ultralytics` imports (Stage 4 scope, explicitly not inherited here); anything in `representation/`, `topology/`, `anomaly/`, `knowledge_graph/`, `training/`.

## 3. Commands actually executed (in order)

```
git log --oneline -5
git status --short
find src/mem/preprocessing -type f -name "*.py" | sort
python -c "import cv2"                                        # ModuleNotFoundError (baseline, before install)
PYTHONPATH=src python -c "import mem.preprocessing.pipeline"   # ModuleNotFoundError: cv2 (confirms blocker)
pip install --quiet opencv-python-headless                    # resolved version 5.0.0
python -c "import cv2; print(cv2.__version__)"                # 5.0.0
PYTHONPATH=src python -m pytest -q                              # post-install, pre-fix: 4 collection errors (ImportError: RawNormalizer), 12 skipped
PYTHONPATH=src python -c "import mem.preprocessing.stain as s; print(s.__file__, hasattr(s,'RawNormalizer'))"  # confirmed package shadowing
rm src/mem/preprocessing/stain/normalizer.py src/mem/preprocessing/stain/__init__.py && rmdir src/mem/preprocessing/stain
PYTHONPATH=src python -c "import mem.preprocessing.stain as s; print(s.__file__, hasattr(s,'RawNormalizer'))"  # now True
PYTHONPATH=src python -m pytest -q                              # 331 passed, 13 skipped, 0 failed (after stain/pipeline/qc rewrite)
PYTHONPATH=src python -m pytest tests/unit/test_augmentation.py tests/redteam/test_preprocessing_redteam.py -q  # 27 passed (after augmentation.py changes)
PYTHONPATH=src python -m pytest tests/unit/test_stage3_preprocessing.py -q                                      # 16 passed, 2 failed (first run; both test-authoring bugs, not source bugs)
# fixed: compute_saturation channel-count guard (real source bug found by the grayscale test);
# fixed: test's incorrect assumption that random_crop preserves exact image size
PYTHONPATH=src python -m pytest tests/unit/test_stage3_preprocessing.py -q                                      # 18 passed
PYTHONPATH=src python -m pytest -q                               # final: 349 passed, 0 failed, 13 skipped, 0 collection errors
PYTHONPATH=src python -m mem.cli --help                          # exit 0
PYTHONPATH=src python -c "import importlib; importlib.import_module('mem.app.app')"  # fails only at ModuleNotFoundError: streamlit (expected, unrelated to this stage's changes)
grep -n "cv2\|opencv" pyproject.toml requirements*.txt           # confirmed opencv already declared, not new undeclared drift
```

## 4. Test results

- **Final full suite: 349 passed, 0 failed, 13 skipped, 0 collection errors.** (Stage 2 baseline was 267/0/17/0.)
- **+18 new tests**, all passing, in `tests/unit/test_stage3_preprocessing.py`.
- **Skip count dropped from 17 to 13**, not because tests were removed, but because 4 test files' `pytest.importorskip("cv2", ...)` guards no longer trigger now that `cv2` is installed — those tests (covering the real stain-normalization classes, for the first time in this project's history) now actually run and pass.
- **Remaining 13 skips, all legitimate `torch`-only** (confirmed via `pytest -q -rs`): `test_detection_robustness.py`, `test_persistent_synthetic_run.py`, `test_backbone_dependency_failures.py`, `test_stage4a_cpu_pipeline.py`, `test_backbone_freezing.py`, `test_backbones.py`, `test_calibration.py`, `test_device_policy.py`, `test_global_local_attention.py`, `test_optional_backbones.py`, `test_reproducibility.py`, `test_supcon.py`, `test_synthetic_dataset.py`. `torch` was not installed this stage (explicitly out of scope — it is Stage 4/5's dependency, not preprocessing's).
- **No real dataset was acquired or read.** Every test uses synthetic fixtures: `PIL.Image.new(...)` solid-color images and `numpy` arrays constructed inline, never real microscopy images.

## 5. Evidence artifact locations

- `docs/stages/STAGE_3_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 3 sections.
- `tests/unit/test_stage3_preprocessing.py` — the new tests are the evidence; no separate run-manifest artifact was produced for this stage (preprocessing has no CLI entry point of its own yet — `PreprocessingPipeline` is called directly by its two Python callers, not through `mem.cli`).
- `git status --short` in the working tree shows the exact file-level diff (nothing committed; `stain/__init__.py` and `stain/normalizer.py` show as deleted).

## 6. Known limitations and residual risks

1. **`scripts/run_research_results.py:68` will now raise `TypeError`** calling `pipeline.run_qc()` with no arguments against the new `run_qc(image_paths)` signature. This is intentional fail-closed behavior (the alternative — silently keeping the fabricated-result signature — was rejected as a contract violation) but means that script does not currently run end-to-end; updating it is flagged as a next action, out of this stage's "preprocessing" scope.
2. **Real Macenko normalization is a simplified SVD-based estimate**, not the full published algorithm with proper stain-vector angle selection — `stain.py`'s own class docstring already says so; this stage did not change or claim otherwise about its scientific fidelity, only made it actually executable.
3. **No real-microscopy validation was performed or claimed.** The contract's "REAL-DATA GATE" section (before/after montages, morphology-preservation inspection, per-source/class failure logging, raw-vs-normalized-vs-augmentation-only comparison) requires real data that this stage was prohibited from downloading. Status for this dimension: **REAL_DATA_VALIDATION_PENDING**.
4. **`safe_load.py` and `image_validation.py` remain two parallel, un-reconciled "safe loading" implementations** — `PreprocessingPipeline.process()` uses the thinner one (`safe_load.py`); the stronger one (`image_validation.py`'s `SafeImageDecoder`, with format allowlist, decompression-bomb handling, EXIF stripping) is tested but not wired into the pipeline. Not reconciled this stage (out of bounded scope — see `DECISIONS.md`).
5. **Worker-count invariance for `augment_view` is documented as a contract, not empirically verified** — no multi-worker dataloader exists yet to test against (Stage 4+ scope).
6. **`compute_compression_artifact_proxy`'s O(h·w/64) nested-loop blockiness scan** was inspected but not touched — functionally fine for the small fixtures tested, not evaluated at full-resolution real-image scale (not a contract requirement this stage, noted for completeness).
7. `opencv-python-headless` installation is a real, intentional environment change (not a dataset/weight download) — needed for genuine execution of the Macenko/Reinhard/saturation code paths. No project-scoped virtualenv exists yet (carried forward from Stage 0/1/2); recorded in `pyproject.toml`'s `detection` extra already, so this is "finally installing a declared dependency," not introducing an undeclared one.

## 7. Stage status

**Preprocessing (safe loading, QC, stain normalization, augmentation determinism/provenance): SYNTHETIC_VALIDATED.**
**Real-data morphology preservation: REAL_DATA_VALIDATION_PENDING.**
**`scripts/run_research_results.py` end-to-end execution: BLOCKED** (by the intentional, correct fail-closed signature change — not a regression to be silently worked around).

No fabricated test results, metrics, or dataset statistics. The one fabrication found in the pre-existing code (`run_qc()`'s hardcoded mock result) was removed, not extended or disguised.

## 8. Next-stage prerequisites

For Stage 4 (detector: YOLO/Ultralytics cell localization) to build on this cleanly:

1. `PreprocessingPipeline.process()` is stable and returns real `(QCResult, StainNormalizationResult)` metadata — Stage 4's patch-extraction code can call it directly rather than re-implementing QC/normalization.
2. `detection/yolo.py`'s eager `torch`/`ultralytics` imports (`KNOWN_ISSUES.md` item 1/15) are explicitly Stage 4's own scope to fix, not inherited as a pre-existing blocker from here — same pattern this stage just resolved for `preprocessing/stain`.
3. `Augmenter.augment_view()`'s replayable per-view seed derivation is ready for a real dataloader to call once Stage 4/5 introduces one; its worker-count-invariance contract (item 24 in `KNOWN_ISSUES.md`) should be verified empirically as soon as a multi-worker loader exists.
4. `scripts/run_research_results.py`'s now-broken `run_qc()` call site (item 9 in `IMPLEMENTATION_PLAN.md`'s next actions) is not a Stage 4 prerequisite, but should be fixed before anyone relies on that script's output.
