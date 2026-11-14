# Stage 4 Report: Detector (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_3_REPORT.md`, `docs/HANDOFF.md` (Stage 3 baseline: 349 passed / 0 failed / 13 skipped / 0 collection errors; `detection/yolo.py`'s eager `torch`/`ultralytics` imports flagged as Stage 4's own scope).
- `src/mem/detection/` in full: `yolo.py` (48 lines, eager imports, pre-Stage-4), `backend.py` (387 lines, already a complete lazy-import adapter+mock backend), `metrics.py` (302 lines), `patch_extraction.py` (443 lines, already a complete provenance-preserving implementation), `pipeline.py` (38 lines, dead/broken), `__init__.py`.
- Every importer of `mem.detection.yolo`/`mem.detection.backend` (`grep -rn`) across `src/`, `tests/`, `scripts/`, to determine which implementation was actually reachable/depended-on before changing anything (same method Stage 3 used for the stain-package shadow).
- `src/mem/app/app.py` (imports `MEMDetector` but never instantiates it), `scripts/run_smoke_test.py` (instantiates it directly, with the same dangerous default), `tests/edge_cases/test_detection_robustness.py`, `tests/redteam/test_detection_redteam.py`, `tests/smoke/test_stage3_mock_pipeline.py`, `tests/unit/test_detection_metrics.py`.
- `src/mem/data/validator.py` (`validate_membership`, `check_label_promotion_risk` from Stage 2), `src/mem/governance/gates.py` (Stage 1's `GateVerifier`), `src/mem/data/splitting/split_lock.py` (`ManifestLeakageGuard`, Stage 2), to determine what to wire the new training-gate/selection-bias modules onto.
- `pyproject.toml` to confirm `torch`/`ultralytics`/`opencv-python` were already declared (not new undeclared dependencies).

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| Rewrote `MEMDetector` as a lazy-loading shim delegating to `backend.UltralyticsYOLODetector` | `src/mem/detection/yolo.py` | Same shadow-duplicate pattern as Stage 3's `preprocessing/stain/`: `backend.py` already had the correct lazy-import, config-validated, mock-capable implementation, while `yolo.py` eagerly imported `torch`/`ultralytics` *and* constructed a real `YOLO(model_variant)` (triggering a real weights download) the moment it was instantiated — confirmed to actually happen during this stage (see item below). Delegating preserves `MEMDetector`'s public interface for its three real callers while eliminating the construct-time load. |
| **Incident, caught and fixed:** a real `yolo11n.pt` was downloaded into the repo root during test development, after installing `ultralytics` made the real backend reachable for the first time | (none committed — the file was untracked and deleted immediately) | Installing `ultralytics` (needed to exercise any real backend code path at all) made `test_ultralytics_missing_error` and `test_detection_robustness.py`'s detector-constructing tests reach `ultralytics.YOLO("yolo11n.pt")` for real, which auto-downloads. Caught via `find . -iname "*.pt"` immediately after the first full-suite run with `ultralytics` installed; the file was deleted and confirmed never to have reached git. See `KNOWN_ISSUES.md` #29 for the full incident record. |
| Rewrote `test_ultralytics_missing_error` to `monkeypatch` the import failure | `tests/redteam/test_detection_redteam.py` | The test's own premise ("ultralytics is missing") must hold deterministically regardless of what's actually installed in the environment; relying on ultralytics' real absence is exactly what caused the incident above. |
| Rewrote `test_empty_image_detection`, `test_boundary_cell_cropping`, `test_corrupt_image_fail_closed` to use `MockDetector` and the current `PatchExtractor.extract_from_box`/`PreprocessingPipeline.process()` contracts | `tests/edge_cases/test_detection_robustness.py` | All three previously used a dead API (`PatchExtractor(detector)`, `.extract(...)`) that doesn't exist on the current classes, and two of them constructed a real detector with no mock override, inheriting the same real-download risk. `test_corrupt_image_fail_closed` additionally asserted an exception where Stage 3 deliberately documented a `(None, {"error": ...})` return instead — demonstrated from Stage 3's own report/docstring before changing the assertion, per the contract's instruction. |
| `DetectorConfig.fallback_model_name` now defaults to `None`; new `allow_fallback: bool = False` gate; `get_model_info()` reports an explicit `requested_vs_actual_mismatch` boolean | `src/mem/detection/backend.py` | Previous default (`fallback_model_name="yolov8n.pt"`, always attempted) was a real instance of the contract's named "no silent fallback to another architecture" risk — a v8 model could silently replace a requested v11 model with the caller's config reporting `status: "completed"` either way. |
| Added `ap_methodology`/`is_coco_style_ap` fields and an `AP_METHODOLOGY` module constant; expanded docstrings | `src/mem/detection/metrics.py` | `compute_ap` is VOC-11-point interpolation, but its output used bare `map50`/`map50_95` keys indistinguishable by name from COCO-style AP — the contract's named risk exactly. Kept non-breaking (existing `map50` key/one existing test assertion unchanged) and pointed callers needing primary benchmark numbers at `UltralyticsYOLODetector.validate()`'s real Ultralytics-computed metrics instead. |
| Rewrote `run_detection_pipeline` onto `create_detector`/`PatchExtractor.extract_from_box`, with an explicit `backend: str = "mock"` default | `src/mem/detection/pipeline.py` | Previous version called `PatchExtractor(detector)`/`.extract(...)`, neither of which exist on the current classes — confirmed dead/unreachable code (nothing calls this function anywhere in the repo). Rewritten onto real APIs; defaults to the mock backend so no future caller accidentally defaults into real network access. |
| Updated detector/patch-extraction calls to the current API; detector backend selectable via `MEM_SMOKE_DETECTOR_BACKEND` env var (default `mock`) | `scripts/run_smoke_test.py` | Same dead-API bug as `pipeline.py`, plus the same real-download-by-default risk as `yolo.py`. Updated for static correctness; not executed as part of this stage (depends on later-stage modules too). |
| New modules: `verify_weights_provenance`/`compute_file_sha256`/`ApprovedWeightsSource` | `src/mem/detection/weights_provenance.py` (new) | Contract's DETECTOR section requires "authorized weights acquisition with source and hash" — this is the verification mechanism (hash-against-registry check), not a downloader; no real weights are fetched by this module or its tests. |
| New module: `require_training_gate`/`TrainingGateResult`/`TrainingGateError` | `src/mem/detection/training_gate.py` (new) | Contract's TRAINING GATES section: training must require an approved source registry, completed duplicate review, a locked split, and genuine membership validation (via Stage 2's `validate_membership` — a `split=` string alone does not satisfy it). |
| New module: `compute_selection_bias_report`/`SelectionBiasReport`/`MissedCellRecord` | `src/mem/detection/selection_bias.py` (new) | Contract's DETECTOR SELECTION BIAS section: record detection recall and explicit missed-ground-truth-cell examples, distinguishing `ground_truth`/`direct_crop`/`detector_crop` experiment kinds. |
| 19 new tests covering fallback-disabled-by-default, model-info mismatch reporting, AP methodology labeling, weights-provenance verification (approved/unapproved/name-mismatch/missing-file), training-gate pass/fail-by-reason/membership-rejection/multi-reason-reporting, selection-bias recall/missed-cells/experiment-kind-distinction/zero-ground-truth, and lazy-construction-never-loads-a-model | `tests/unit/test_stage4_detector.py` (new file) | Directly implements the contract's Stage 4 TESTS/ACCEPTANCE requirements. |
| New Colab launcher notebook: pinned-commit clone, Drive mount, `env-preflight`, full test-suite reproduction, synthetic-data staging, a mock-backend-only detector+patch-extraction sanity run, persistent artifact save+resume-verify | `notebooks/colab_detector_launcher.ipynb` (new) | Contract's COLAB SUPPORT section. Written against the repository's actual current APIs (verified each referenced function exists); not executed inside a real Colab runtime (none available this stage) — status `IMPLEMENTED_UNVERIFIED`. |

**Not changed:** `backend.py`'s `train()`/`validate()`/`predict()`/`export()` method bodies (already correct — lazy import, real Ultralytics metrics in `validate()`); `patch_extraction.py` (already a complete, correct implementation; not touched beyond being called correctly from `pipeline.py`/the rewritten tests); `mem.cli train_detector`/`evaluate_detector`/`extract_patches` (remain intentional fail-closed stubs — wiring them to the modules built this stage is flagged, not done); anything in `representation/`, `topology/`, `anomaly/`, `knowledge_graph/`, `training/`, `app/`.

## 3. Commands actually executed (in order)

```
git log --oneline -5
git status --short
python -c "import torch"                                       # ModuleNotFoundError (baseline)
python -c "import ultralytics"                                  # ModuleNotFoundError (baseline)
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu   # 2.15.0+cpu
pip install --quiet ultralytics                                 # 8.4.210
PYTHONPATH=src python -m pytest -q                               # 3 failed, 414 passed, 1 skipped
PYTHONPATH=src python -m pytest -q <3 failing tests> -v          # inspected failure causes
grep -rn "from mem.detection.yolo|MEMDetector|from mem.detection.backend|create_detector" src tests scripts
find . -iname "*.pt"                                             # found ./yolo11n.pt -- the incident
rm -f yolo11n.pt                                                 # deleted immediately
find "C:\Users\...\Ultralytics" -iname "*.pt"                     # confirmed no other cached weights
# (edited yolo.py, backend.py, metrics.py, pipeline.py, run_smoke_test.py,
#  test_detection_robustness.py, test_detection_redteam.py; added weights_provenance.py,
#  training_gate.py, selection_bias.py, test_stage4_detector.py)
PYTHONPATH=src python -m pytest -q                                # 417 passed, 1 skipped, 0 failed
PYTHONPATH=src python -m pytest -q tests/unit/test_stage4_detector.py  # 19 passed
PYTHONPATH=src python -m pytest -q                                # final: 436 passed, 1 skipped, 0 failed, 0 errors
PYTHONPATH=src python -m mem.cli --help                           # exit 0
find . -iname "*.pt" -not -path "./.git/*"                        # empty -- confirms no weight files remain
grep -n "^import torch\|^from torch\|^import ultralytics\|^from ultralytics" src/mem/detection/*.py  # empty -- confirms all lazy
python -c "import json; json.load(open('notebooks/colab_detector_launcher.ipynb'))"  # valid JSON
```

## 4. Test results

- **Final full suite: 436 passed, 1 skipped, 0 failed, 0 collection errors.** (Stage 3 baseline, torch absent, was 349/0/13/0.)
- **+19 new tests**, all passing, in `tests/unit/test_stage4_detector.py`.
- **1 remaining skip**, legitimate and unrelated: `tests/redteam/test_backbone_dependency_failures.py` skips because `torchvision` is now installed (it specifically tests the torchvision-absent path).
- **No real dataset was acquired or read.** Every test uses synthetic fixtures or `MockDetector` — zero tests in this stage construct a real `UltralyticsYOLODetector`/`MEMDetector` and call `.predict()`/`.detect()` on it.
- **One real weights file was downloaded as an incident during development** (not as part of the final, passing test suite's intended behavior) — caught, deleted, and the responsible code fixed so the final suite cannot trigger it. See section 6.

## 5. Evidence artifact locations

- `docs/stages/STAGE_4_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 4 sections.
- `tests/unit/test_stage4_detector.py` — the new tests are the evidence; no separate run-manifest artifact was produced (the detector has no wired CLI entry point yet).
- `notebooks/colab_detector_launcher.ipynb` — written, JSON-validated, not executed in a real Colab runtime.
- `git status --short` shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **A real model-weights download incident occurred and was corrected during this stage** (`KNOWN_ISSUES.md` #29) — recorded in full rather than quietly fixed, because it is exactly the risk category the contract is most concerned with, and future stages must not re-introduce a test or script that constructs a real detector backend without `backend="mock"`.
2. **`mem.cli train_detector`/`evaluate_detector`/`extract_patches` remain unwired fail-closed stubs.** The underlying modules (`backend.py`, `patch_extraction.py`, this stage's `training_gate.py`) are ready, but wiring them into an actual CLI-driven training entry point is a larger integration decision deferred to Stage 5+.
3. **No real detector training, validation, or inference against real images was performed or claimed.** Status for this dimension: **REAL_DATA_VALIDATION_PENDING**.
4. **The Colab notebook has not been executed inside an actual Colab runtime.** Status: **IMPLEMENTED_UNVERIFIED**.
5. **`weights_provenance.py`/`training_gate.py`/`selection_bias.py` are not called by any pipeline automatically** — they exist and are unit-tested in isolation, consistent with how Stage 2's `generate_audit_summary` was left unwired.
6. **Per-dataset label mapping (Stage 2 finding) is unrelated to and unaffected by this stage** — the detector operates on WBC/RBC/Platelet localization labels, not per-dataset disease labels, and no disease-interpretation code was found or added anywhere in `src/mem/detection/`.
7. `scripts/run_smoke_test.py` was updated for static correctness but **not executed** this stage (it also depends on later-stage modules — topology, anomaly, knowledge-graph — out of Stage 4's scope to validate).

## 7. Stage status

**Detector backend abstraction, metrics, patch extraction, training-gate/weights-provenance/selection-bias modules: SYNTHETIC_VALIDATED.**
**Real detector training/benchmark accuracy: REAL_DATA_VALIDATION_PENDING.**
**CLI-driven training entry point: NOT_STARTED** (intentional fail-closed stubs, unchanged).
**Colab launcher notebook: IMPLEMENTED_UNVERIFIED** (not run in a real Colab session).

No fabricated test results, metrics, or training runs. The one real-weights-download incident that occurred during development is disclosed in full, not omitted, with the fix that prevents its recurrence.

## 8. Next-stage prerequisites

For Stage 5 (representation learning: backbones, GLA, SupCon, trainer, calibration, embeddings) to build on this cleanly:

1. `PatchExtractor`/`backend.py` are stable, tested, and safe to call (no implicit network access) — Stage 5's dataset/dataloader code can depend on patches these produce without further detector-layer changes.
2. `training_gate.require_training_gate` is ready for a real training entry point (detector or representation) to call once one exists; it is not itself a prerequisite Stage 5 must build, just available if useful.
3. `torch`/`ultralytics`/`torchvision` are now installed in this ambient environment — Stage 5's backbone/SupCon/trainer tests that were previously `pytest.importorskip`-skipped on `torch` should now be checked for the same "never actually executed" risk Stage 3 found in stain and Stage 4 found in the detector backend, before assuming they already pass for real.
4. `mem.cli train_detector`/`evaluate_detector`/`extract_patches` wiring (item 2 above) is not a Stage 5 prerequisite but should be tracked as a follow-up for whichever stage first needs a real CLI-driven training run.
