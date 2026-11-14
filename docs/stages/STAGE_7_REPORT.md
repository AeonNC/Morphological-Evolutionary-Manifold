# Stage 7 Report: Rare-Cell Anomaly Detection (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_6_REPORT.md`, `docs/HANDOFF.md` (Stage 6 baseline: 494 passed/2 skipped/0 failed/0 collection errors).
- `src/mem/anomaly/` in full: `__init__.py` (1-line placeholder), `models.py` (87 lines — `AnomalyDetector`, `DeepSVDD`, `SVDDTrainer`), `evaluator.py` (75 lines — `AnomalyEvaluator`), `mixtures.py` (45 lines — `MixtureBuilder`).
- Every importer of `mem.anomaly.*` (`grep -rln`): `scripts/run_research_results.py`, `scripts/run_smoke_test.py`, `src/mem/app/app.py` (not touched — out of scope, see `DECISIONS.md`).
- `tests/` — confirmed **zero** existing tests reference `mem.anomaly` anywhere, prior to this stage.
- `src/mem/data/validator.py` (Stage 2's `validate_membership`/`check_label_promotion_risk`) and `src/mem/preprocessing/fit_guard.py` (`FitGuard`) for reuse.
- `src/mem/governance/split_lock.py` (`SplitLock.group_identifiers` shape) for how a locked split's membership would be supplied by a real caller.
- `sklearn` availability (`1.9.1`, already declared in `pyproject.toml`/`requirements.txt`, already installed).

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| **New module**: `DistanceToCenterDetector`, `MahalanobisDetector`, `KNNDistanceDetector`, `IsolationForestBaseline`, `OneClassSVMBaseline` — five structurally distinct baselines, each `fit(X_train, record_ids=None, train_record_ids=None)`/`score(X)`, membership-checked via the existing `FitGuard` when IDs are supplied | `src/mem/anomaly/baselines.py` | Contract's METHODS requirement (distance-to-center, Mahalanobis, kNN, Isolation Forest, One-Class SVM); NAMING requirement (none of these may be confused with a trained Deep SVDD — none has a `.trainer`/`.optimizer`). |
| Rewrote `AnomalyDetector.__init__`/added `.fit()`; `DeepSVDD` encoder linear layers now `bias=False`; added `SVDDTrainer.check_collapse()`/`SVDDCollapseReport`; `predict()` now raises `AnomalyDetectorNotFittedError` if `.fit()` was never called | `src/mem/anomaly/models.py` | `AnomalyDetector` previously set `self.trainer.center = torch.randn(128)` at construction ("Mock center for smoke run") and `.predict()` would score against that random center through an untrained encoder — structurally a distance baseline wearing the "Deep SVDD" name, never trained anywhere in this project's history. `.fit()` now performs real `SVDDTrainer.train_step` gradient steps toward a training-set-derived center; collapse detection catches the standard Deep SVDD degenerate-solution failure mode. |
| Rewrote `AnomalyEvaluator.evaluate()`, `.fit_threshold()`, `.plot_roc_curve()`, `.predict_bag()`, `.evaluate_mixtures()`; added `LockedThreshold`/`ThresholdNotLockedError`/`ThresholdAlreadyLockedError`/`BagSizeEffectReport`/`measure_bag_size_false_positive_effect()` | `src/mem/anomaly/evaluator.py` | All four original methods returned or plotted hardcoded constants unconditionally — `evaluate()`'s own docstring said "MOCK: Returns research-grade metrics for the smoke run"; `fit_threshold()` set `self.threshold = 1.25` without reading its arguments at all ("Mock threshold for smoke run"); `evaluate_mixtures()` returned a fixed three-prevalence dict regardless of input; `plot_roc_curve()` plotted a hand-drawn fixed curve. This is exactly contract rule 13's prohibited "fake metric fallback," consumed downstream by `scripts/run_research_results.py` as a real research finding. Every metric is now computed from the real scores/labels via `sklearn`; threshold locking is immutable once set and records its objective/sample counts; the bag-size effect is now a real measured experiment. |
| Rewrote `MixtureBuilder` entirely: constructor now takes `cell_label_col`/`patient_diagnosis_col` (rejects identical columns), runs `check_label_promotion_risk`, validates `locked_member_ids` via `validate_membership`, uses a local seeded `numpy` RNG; added `BagProvenance`/`MixtureBag` dataclasses, `all_normal_bags()`, `allow_cell_reuse` disclosure, source-confounding classification | `src/mem/anomaly/mixtures.py` | The original sampled directly from a raw `disease_label` column with no locked-split integration, no cell-vs-patient label distinction, no recorded provenance beyond raw dicts, no source-confounding awareness, and unseeded global `random` — combining the "caller-provided split string is insufficient" and "a cell from a leukemia patient is not automatically malignant" risks the contract names explicitly. |
| 48 new tests: baseline finiteness/shape/separation/not-fitted-guard (12), membership/leakage rejection for every detector type (6), Deep SVDD real-training/collapse-detection/structural-distinctness (5), threshold locking/relock-rejection/low-sample-support (3), real-metric sanity including explicit non-equality to the old mock constants (4), bag aggregation + real measured bag-size effect (2), the full mixture-design battery (14), end-to-end `evaluate_mixtures` (1) | `tests/unit/test_stage7_anomaly.py` (new file) | Directly implements the contract's Stage 7 TESTS list. |

**Not changed:** `app.py` (out of scope — belongs to the contract's final application TASK block, not Stage 7's; see `DECISIONS.md`'s correction of an earlier mislabeling); `scripts/run_research_results.py`/`run_smoke_test.py` (their anomaly call sites are now broken against the new APIs — documented, fail-closed, consistent with how Stages 3/4/5 left those scripts' other call sites); `knowledge_graph/`; anything in `detection/`, `preprocessing/`, `models/`, `topology/`, `training/` beyond what was already changed in prior stages.

## 3. Commands actually executed (in order)

```
git log --oneline -5; git status --short                                 # confirmed Stage 6 baseline, 63 files dirty, HEAD ba27461
PYTHONPATH=src python -m pytest -q                                       # 494 passed, 2 skipped (baseline, before any Stage 7 change)
find src/mem/anomaly -type f -name "*.py"; wc -l src/mem/anomaly/*.py    # inventoried: models.py (87), evaluator.py (75), mixtures.py (45), __init__.py (1)
grep -rln "mem\.anomaly" --include="*.py" src scripts                    # found scripts/run_research_results.py, run_smoke_test.py, src/mem/app/app.py
grep -rln "anomaly" tests/ --include="*.py"                               # empty -- zero existing tests for this module, confirmed
python -c "import sklearn; print(sklearn.__version__)"                   # 1.9.1, already installed/declared -- no new install needed
grep -n "scikit-learn" pyproject.toml requirements*.txt                  # confirmed already declared
# wrote src/mem/anomaly/baselines.py; rewrote models.py, evaluator.py, mixtures.py
PYTHONPATH=src python -c "import mem.anomaly.baselines, mem.anomaly.models, mem.anomaly.evaluator, mem.anomaly.mixtures"  # imports OK
PYTHONPATH=src python -c "<manual smoke test: all 5 baselines fit/score on synthetic separated clusters, finite + correctly separating>"
PYTHONPATH=src python -c "<manual smoke test: AnomalyDetector not-fitted guard, real .fit(), collapse_report, AnomalyEvaluator.fit_threshold/evaluate, FitGuard membership rejection>"
PYTHONPATH=src python -c "<manual smoke test: MixtureBuilder provenance/confounding/all_normal_bags/column-collision-rejection/membership-rejection>"
# wrote tests/unit/test_stage7_anomaly.py (48 tests)
PYTHONPATH=src python -m pytest tests/unit/test_stage7_anomaly.py -q     # 1 failure found: evaluate_mixtures() didn't unwrap MixtureBag.cells -- fixed
PYTHONPATH=src python -m pytest tests/unit/test_stage7_anomaly.py -q     # 48 passed
PYTHONPATH=src python -m pytest -q                                       # final: 542 passed, 2 skipped, 0 failed, 0 collection errors
```

## 4. Test results

- **Final full suite: 542 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 6 baseline was 494/2/0/0.)
- **+48 new tests**, all passing, in `tests/unit/test_stage7_anomaly.py`.
- **2 skips unchanged**, both legitimate, carried from Stage 5 (dependency-absent-path tests, unrelated to anomaly detection).
- **No real dataset, patient labels, or model weights were used anywhere.** Every test uses `numpy`-generated feature vectors and hand-constructed synthetic record dicts (`record_id`/`disease_label`/`source` fields), never real cell images, embeddings extracted from real images, or real patient metadata.
- **Not executed:** any claim of a clinical detection limit from the artificial mixtures — the contract explicitly prohibits this, and no code or test in this stage makes such a claim. The CUDA/GPU training path was also not exercised (no GPU present; same limitation carried from Stage 4/5).

## 5. Evidence artifact locations

- `docs/stages/STAGE_7_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md` (items 53-58), `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 7 sections. `docs/KNOWN_ISSUES.md` item 49 and `docs/DECISIONS.md`'s Stage 6 app.py entry were also corrected this stage (an earlier handoff mislabeled the application-stage scope as "Stage 7's").
- `tests/unit/test_stage7_anomaly.py` — the new tests are the evidence; no separate run-manifest artifact was produced (the anomaly subsystem has no CLI entry point of its own — `AnomalyDetector`/`AnomalyEvaluator`/`MixtureBuilder` are called directly by their two Python script callers, both of which remain out of this stage's scope to fix).
- `git status --short` in the working tree shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **`scripts/run_research_results.py`'s `run_stage_4_anomaly` method is now broken against the rewritten APIs** (`detector.predict()` called before `.fit()`; `evaluator.evaluate(scores)` missing the now-required `labels` argument). This is intentional fail-closed behavior, not a new regression in practice — that script already fails earlier in its own pipeline (preprocessing/calibration stages, per `KNOWN_ISSUES.md` #21/#38) before ever reaching this call site. Fixing it is a follow-up task for whichever stage/cleanup pass owns that script's full repair across all five now-broken stages.
2. **No real-data evaluation was performed or claimed.** The contract's prevalence/threshold/metrics work is validated against synthetic record dicts and `numpy`-generated feature vectors only. Status for this dimension: **REAL_DATA_VALIDATION_PENDING**.
3. **Mixture-design hard negatives (benign immature/reactive morphology) are not available** in this synthetic-only context — `MixtureBuilder`'s normal/abnormal split is a binary `disease_label` distinction only, with no concept of a "hard negative" class. Flagged as a limitation per the contract's REFERENCE DATA section, not fabricated.
4. **`AnomalyDetector`/`baselines.py`/`MixtureBuilder` are not wired into any CLI command**, consistent with Stage 6's `population.py`/`population_analysis.py` and Stage 4's `weights_provenance`/`training_gate`/`selection_bias` — all exist and are tested, none are reachable from `mem.cli`.
5. **`OneClassSVMBaseline`/`IsolationForestBaseline` use sklearn defaults for `nu`/`contamination`/`n_estimators`** rather than any dataset-specific tuning — appropriate for a baseline comparator, not claimed as optimized.
6. **The Deep SVDD collapse check is a single-batch heuristic** (`embedding_std` across one forward pass) rather than a running statistic tracked across training — sufficient to catch the test's deliberately-collapsed case and confirm healthy training is not flagged, but not a continuously-monitored training-time safeguard.
7. `requirements_current.txt`, tracked `src/mem.egg-info/`, and the lack of a pinned project venv remain open from Stage 0/1 (unrelated to this stage).

## 7. Stage status

**Anomaly baselines, Deep SVDD training/collapse-detection, threshold locking, real metrics, and mixture-design provenance/leakage-guards: SYNTHETIC_VALIDATED.**
**Real-data clinical/MRD validation, and any detection-limit claim from artificial mixtures (explicitly prohibited): REAL_DATA_VALIDATION_PENDING.**
**`scripts/run_research_results.py`'s anomaly-stage call site: BLOCKED** (fail-closed by design, not a new regression — see limitation 1).

No fabricated test results, metrics, or dataset statistics. The severe pre-existing fabrication found in `AnomalyEvaluator` (hardcoded metrics/threshold/ROC curve) was removed outright, not extended or disguised, and the related Deep-SVDD-naming violation in `AnomalyDetector` was fixed at its root (a real, required `.fit()` call) rather than patched around.

## 8. Next-stage prerequisites

For Stage 8 (knowledge graph: evidence-backed biomedical context, without invented molecular supervision) to build on this cleanly:

1. Nothing in this stage's `mem.anomaly` work is a prerequisite for Stage 8 — the knowledge graph is a separate, literature/pathway-resource-backed subsystem with no data dependency on anomaly scores or embeddings.
2. If Stage 8 (or a later integration stage) wants to annotate an anomaly-flagged cell cluster with knowledge-graph context, the contract's own MATHEMATICAL SAFETY-adjacent distinction applies directly: "an anomaly is not confirmed leukemia" (this stage) and "an image cluster does not inherit every molecular feature of its nearest class" (Stage 8's own TASK block) are two independent non-claims that must both continue to hold — neither stage's output should be treated as evidence for the other without new, real validation.
3. The reused `FitGuard`/`validate_membership`/`check_label_promotion_risk` pattern (now applied in Stages 2, 3, and 7) is available for Stage 8 too, if knowledge-graph node/edge construction ever needs to validate that a biological claim's supporting image cluster came from a genuinely locked split — though Stage 8's own TASK block is primarily about literature/pathway evidence, not image-derived claims, so this may not be needed.
4. `scripts/run_research_results.py`'s cumulative breakage (now spanning Stages 3, 5, and 7) should be fixed in one pass by whichever stage or cleanup effort owns that script, rather than piecemeal — attempting a partial fix risks leaving it in a fourth distinct broken state.
