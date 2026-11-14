# Stage 9 Report: Integration & Reporting (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_8_REPORT.md`, `docs/HANDOFF.md` (Stage 8 baseline: 587 passed / 2 skipped / 0 failed / 0 collection errors; `scripts/run_research_results.py` broken across Stage 3/5/7/8 call sites, flagged for "one consolidated fix").
- `src/mem/reporting/` in full: `ablations.py` (35 lines, hardcoded MOCK), `metrics.py` (40 lines, flat-only bootstrap), `release_gate.py` (484 lines, real), `report_builder.py` (263 lines, real), `reproducibility.py` (42 lines, a second fake-status `RunManifest`), `claim_linter.py` (246 lines, confirmed dead/unimported).
- `src/mem/governance/run_manifest.py`, `schema_versioning.py`, `artifact_inventory.py`, `claim_linter.py` (the real, actively-used 358-line implementation) — all Stage 1-era modules, reused rather than duplicated.
- Every importer of `reporting.ablations`, `reporting.reproducibility`, `reporting.claim_linter`, and `reporting.metrics` (`grep -rln`), to establish what was actually dead vs. load-bearing before changing anything.
- `scripts/run_research_results.py` (broken at 4 independently-documented call sites) and `scripts/run_smoke_test.py` (broken at a 5th, plus a pre-existing unrelated Windows-console encoding failure).
- `src/mem/preprocessing/pipeline.py::run_qc`, `src/mem/topology/pipeline.py::analyze`/`plot_manifold`, `src/mem/anomaly/models.py::AnomalyDetector`, `src/mem/anomaly/evaluator.py::AnomalyEvaluator` — the real current APIs each broken call site needed to be rewired onto.

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| **New module**: `ExperimentEntry`/`ExperimentRegistry`/`EvaluationStatus` + `build_core_comparison_registry()` pre-registering all 7 named CORE COMPARISONS, every entry starting `NOT_STARTED` | `src/mem/reporting/experiment_registry.py` (new) | Contract's PRE-SPECIFY requirement: every comparison declared before any result exists, with `record_run()` the only path off `NOT_STARTED`, always paired with an honest log note. |
| Removed `AblationStudy.run_all()`'s hardcoded MOCK table (GLA/TDA/SupCon fixed AUPRC numbers); `run_all()` now requires a real per-run `DataFrame` and raises `NoAblationDataError` with no fallback; computes a genuine Welch's t-test per component/metric group | `src/mem/reporting/ablations.py` | 7th shadow-coverage/fabrication incident found this stage — see KNOWN_ISSUES #69. |
| Added `group_ids`-aware bootstrap resampling to `MetricAggregator.bootstrap_metric`, returning an explicit `unit_of_independence`; added `paired_bootstrap_difference` for paired same-record comparisons | `src/mem/reporting/metrics.py` | Contract STATISTICS section: "no image-level bootstrap pretending to be patient-level certainty" — the original only resampled flat row indices. |
| **New module**: `VerificationRecord` + `FinalizationPipeline` implementing the contract's exact 6-step finalization order, explicitly rejecting `artifact_inventory.json`/`verification_record.json` from their own inventory's file set | `src/mem/reporting/finalization.py` (new) | Contract's ARTIFACT DESIGN section: avoid circular hashing by construction, not by convention; reuses the same "hash every field except itself" pattern Stage 1's `RunManifest.manifest_hash` already established. |
| Collapsed the second, always-`"verified"` `RunManifest` to a re-export of the real `governance.run_manifest.RunManifest`; `freeze_artifacts()` rewritten over the real, path-guarded `ArtifactInventory` | `src/mem/reporting/reproducibility.py` | 3rd duplicate-class-with-one-fake-twin pattern found (after `SplitLock`/Stage 2 and `calibration`/Stage 5) — see KNOWN_ISSUES #71. |
| Full rewrite: fixed all 4 previously-documented broken call sites; replaced every fixed "scientific_insight" narrative string with one derived from an actually-computed value; generates its own tiny synthetic images/embeddings; records real experiment-registry entries; finalizes via `FinalizationPipeline` with a real `ClaimLinter` pass over the generated report | `scripts/run_research_results.py` | Stage 7's own recommendation ("one consolidated fix, not piecemeal"); the fixed-narrative-string pattern was a second, previously-undocumented fabrication found while fixing this file — see KNOWN_ISSUES #70. |
| New restartable Colab notebook: pinned-commit clone, deliberate Drive mount, `env-preflight`, full-suite reproduction, `run_research_results.py` execution, copy-to-persistent-storage with post-copy `FinalizationPipeline.load_and_verify`, and a resume-after-restart cell | `notebooks/colab_stage9_runner.ipynb` (new) | Contract's COLAB section; written against real APIs, smoke-tested locally via its non-Colab fallback path, not run inside an actual Colab session. |
| 20 new tests: experiment-registry validation/duplicate-rejection/honest-status-transition (5), ablation real-aggregation/no-mock-fallback (4), group-aware-vs-flat bootstrap with a real measured CI-width difference (4), non-circular finalization/tamper-detection (4), reproducibility re-export/no-fabricated-status (3) | `tests/unit/test_stage9_integration.py` (new file) | Directly implements the contract's Stage 9 requirements. |

**Not changed:** `src/mem/reporting/claim_linter.py` (confirmed dead/unimported duplicate of the real `governance/claim_linter.py` — left as a documented known issue, not deleted, since reconciling it was not required by this stage's TASK block); `scripts/run_smoke_test.py`'s own call site (now raises `AttributeError` against the real `RunManifest`, correct fail-closed behavior, not fixed — it was already unrunnable for an unrelated Windows-console encoding reason); `src/mem/app/app.py` (final application stage's scope); `mem.cli` (no new CLI wiring added this stage).

## 3. Commands actually executed (in order)

```
git log --oneline -5; git status --short                               # confirmed Stage 8 baseline, 73 files dirty
PYTHONPATH=src python -m pytest -q                                      # 587 passed, 2 skipped (baseline)
find src/mem -iname "*claim*" -o -iname "*manifest*" -o -iname "*registry*" ...
grep -rln "claim_linter\|ClaimLinter" --include="*.py" src tests scripts   # confirmed reporting.claim_linter is dead
grep -rln "AblationStudy\|run_ablation_study" --include="*.py" src tests scripts  # confirmed only run_research_results.py calls it
grep -rn "from mem.reporting.reproducibility" --include="*.py" src tests scripts  # confirmed only run_smoke_test.py calls it
# wrote experiment_registry.py, rewrote ablations.py/metrics.py/reproducibility.py, wrote finalization.py
PYTHONPATH=src python -c "<manual smoke test: FinalizationPipeline circular-rejection + tamper detection>"
PYTHONPATH=src python -m pytest -q                                      # 587 passed, 2 skipped, 0 failed (no regressions from reporting module changes)
# rewrote scripts/run_research_results.py
rm -rf outputs/research_results && PYTHONPATH=src python scripts/run_research_results.py   # ran end-to-end; claim_lint initially FAILED
# fixed clinical_claim_boundary wording to match the real claim linter's recognized exception markers
rm -rf outputs/research_results && PYTHONPATH=src python scripts/run_research_results.py   # ran end-to-end; claim_lint_passed=True, gate_status=BLOCKED (correct: smoke run, not release-track)
# wrote notebooks/colab_stage9_runner.ipynb
# wrote tests/unit/test_stage9_integration.py
PYTHONPATH=src python -m pytest tests/unit/test_stage9_integration.py -q   # 20 passed, first try
PYTHONPATH=src python -m pytest -q                                      # final: 607 passed, 2 skipped, 0 failed, 0 collection errors
PYTHONPATH=src python -m mem.cli --help                                 # exit 0
find . -iname "*.pt" -o -iname "*.pth" -o -iname "*.ckpt"                # none (outside .git)
```

## 4. Test results

- **Final full suite: 607 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 8 baseline was 587/2/0/0.)
- **+20 new tests**, all passing, in `tests/unit/test_stage9_integration.py`.
- **2 skips unchanged**, both legitimate, carried from Stage 5.
- **`scripts/run_research_results.py` was executed directly, end-to-end, twice** (once before and once after the claim-linter wording fix) — not merely imported or unit-tested. Its real output is in `outputs/research_results/` (gitignored, not committed): `report.md`, `run_manifest.json`, `artifact_inventory.json`, `verification_record.json`, `experiment_registry.json`, plus `metrics/`/`figures/` subdirectories with real CSVs and a real PCA-projection PNG.
- **No real dataset, model weight, or pretrained checkpoint was used anywhere.** Every image and embedding the integration script processes is generated inline by the script itself (`numpy`/`PIL`), explicitly labeled `SYNTHETIC-ONLY` in its own logging and in the generated report.
- **Not executed:** any real backbone training, real detector training, or the 4 of 7 core comparisons requiring one (`cnn_vs_vit`, `vit_vs_vit_gla`, `ce_vs_ce_supcon`, `gt_crops_vs_detected_crops`) — these remain `NOT_STARTED` in the experiment registry, not fabricated.

## 5. Evidence artifact locations

- `docs/stages/STAGE_9_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/KNOWN_ISSUES.md` (#69-77), `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated.
- `tests/unit/test_stage9_integration.py` — the new tests are the evidence for the new modules.
- `outputs/research_results/` (gitignored) — the real, directly-executed output of the rewritten integration script, including its `verification_record.json` referencing a real `artifact_inventory.json` hash.
- `notebooks/colab_stage9_runner.ipynb` — written against real APIs, smoke-tested locally (non-Colab fallback), not run in an actual Colab session.
- `git status --short` in the working tree shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **Only 3 of 7 core comparisons were exercised at the pipeline-mechanics level** (`raw_vs_norm_vs_aug`, `topology_vs_simple_diversity`, `deepsvdd_vs_anomaly_baselines`), each on synthetic data with no scientific conclusion claimed. The other 4 require real backbone/trainer training this stage explicitly did not perform (CPU smoke/pilot runs only, per the contract's CONTROL COMPUTE section) — they remain `NOT_STARTED`, not fabricated as "pending" results.
2. **`ReleaseGateVerifier` correctly reports `BLOCKED` for the integration script's run** — a lightweight synthetic smoke run does not produce the full release-track artifact set (`resolved_config.yaml`, `dataset_fingerprint.json`, `split_lock.json`, etc.). This is accepted as correct gate behavior, not treated as a defect to be worked around.
3. **`src/mem/reporting/claim_linter.py` remains a dead, unused duplicate** of the real, actively-used `governance/claim_linter.py`. Reconciling/deleting it needs explicit future authorization (same standing as the Stage 0-era dead stub packages).
4. **`scripts/run_smoke_test.py`'s `reporting.reproducibility.RunManifest` call site is now broken** (the real class has no `.update_metrics()`/`.data` attribute) — correct fail-closed behavior per this stage's bounded scope, not fixed; that script was already unrunnable for an unrelated, pre-existing reason (Stage 8's finding).
5. **The Colab notebook has not been run inside an actual Colab session** — only its non-Colab local fallback path (`PERSIST_DIR` falling back to a local directory when `google.colab` is unavailable) was smoke-tested.
6. **`MetricAggregator`/`ExperimentRegistry`/`FinalizationPipeline` are not wired into any CLI command** — they are called directly by `scripts/run_research_results.py` and by tests, consistent with every other stage's new modules remaining CLI-unwired (Stages 4/6/7/8).
7. No project-scoped virtualenv exists yet; this stage ran against the same ambient Python 3.13.13 as every prior stage.

## 7. Stage status

**Experiment registry, ablation-aggregation fix, group-aware statistics, non-circular finalization, and the `run_research_results.py` consolidated fix: SYNTHETIC_VALIDATED.**
**Scientific conclusions for the 7 core comparisons: 3 exercised at the pipeline-mechanics level only (no scientific claim made), 4 remain `NOT_STARTED`.**
**Real-data integration/reporting validation: REAL_DATA_VALIDATION_PENDING** (no real dataset was used anywhere in this stage).

No fabricated test results, metrics, or experiment outcomes. The two fabrications found in the pre-existing code this stage (`AblationStudy`'s hardcoded MOCK table, and `run_research_results.py`'s fixed-narrative "insight" strings) were removed, not extended or disguised.

## 8. Next-stage prerequisites

For Stage 10 (the final research-only application) to build on this cleanly:

1. `src/mem/app/app.py`'s hardcoded `st.metric("MCDS Score", "0.642", "Stable")` (KNOWN_ISSUES #49) is explicitly Stage 10's own scope to fix — not touched here, consistent with every prior stage's handling of this item.
2. The experiment registry (`mem.reporting.experiment_registry`) and finalization pipeline (`mem.reporting.finalization`) are stable and real — Stage 10's application can surface registry entries' real `evaluation_status` values directly rather than inventing a display value, and can show `FinalizationPipeline.load_and_verify()` results for a run's integrity status.
3. `scripts/run_research_results.py` is now a real, runnable reference for what an honest synthetic-only run report looks like (explicit `SYNTHETIC-ONLY` labeling, `BLOCKED` release-gate status accepted rather than hidden) — Stage 10's UI should follow the same labeling discipline rather than presenting any number without its synthetic/real-data provenance.
4. The remaining dead `reporting/claim_linter.py` duplicate and the `scripts/run_smoke_test.py` breakage (items 3/4 above) are not Stage 10 prerequisites, but should be addressed in one pass by whoever gets explicit authorization to do repository cleanup.
