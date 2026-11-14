# Stage 10 Report: Research-Only Application (FINAL STAGE) (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

This is the final stage of the Shared Project Contract. There is no Stage 11.

## 1. What was inspected

- `docs/stages/STAGE_9_REPORT.md`, `docs/HANDOFF.md` (Stage 9 baseline: 607 passed / 2 skipped / 0 failed / 0 collection errors; `app.py`'s hardcoded `"MCDS Score": "0.642"` display explicitly flagged as this stage's own scope).
- `src/mem/app/app.py` in full, including the partial rewrite already made by a prior attempt at this same stage that was interrupted mid-work by a transient infrastructure error (not a contract or code problem) — re-verified from scratch rather than trusted.
- Every module `app.py` imports: `mem.data.privacy.scanner`, `mem.detection.backend`, `mem.knowledge_graph.fixtures`, `mem.preprocessing.image_validation`, `mem.preprocessing.pipeline`, `mem.reporting.experiment_registry`, `mem.topology.analyzer`, `mem.topology.metrics`, `mem.anomaly.models`.
- Existing documentation: `README.md`, `docs/CLAIMS.md`, `docs/CLAIM_SCOPE.md`, `docs/COLAB.md`, `docs/DATASETS.md`, `docs/MANUSCRIPT_TEMPLATE.md`, `docs/STAGE0_REPORT.md` (the pre-existing, unverified report from before this contract's own Stage 0 audit — still correctly flagged as unverified, not trusted).

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| **8th shadow-coverage/fabrication incident fixed** (by the interrupted prior attempt, independently re-verified here): `app.py`'s hardcoded `"MCDS Score": "0.642"` display was removed. The current `app.py` contains no hardcoded result anywhere — confirmed by grepping the full module source for `0.642` (zero matches) and by directly executing every page's underlying computation (topology/persistence, Deep SVDD fit+predict, knowledge-graph validation) and observing genuinely different, input-dependent output each time. | `src/mem/app/app.py` | Stage 9 named this exact string as the next and (at the time) last known hardcoded fake result in the project. |
| App rewritten around 7 pages, each wired to a real Stage 1-9 module or explicitly disabled with a stated reason: Home (scope statement), Image Upload & QC (real `SafeImageDecoder` + `PreprocessingPipeline`, with cell-classification explicitly disabled), Cell Detection (real detector interface via `MockDetector`, explicitly labeled as not real localization since no verified weights exist; patch extraction explicitly disabled), Topology & Diversity Index (real `TopologyAnalyzer`/`compute_morphological_diversity_index` on synthetic demo embeddings the user generates in-session), Anomaly Detection (a real, freshly-trained Deep SVDD fit in-session on synthetic data, with collapse detection surfaced), Knowledge Graph (the real, explicitly fictional fixture graph from Stage 8, including live display of AI-proposed-vs-human-reviewed enforcement), Experiment Registry (the real Stage 9 registry, honest `NOT_STARTED` statuses visible). | `src/mem/app/app.py` | Implements the contract's APPLICATION section's preferred page list to the extent each underlying capability actually exists and is validated; anything not yet validated is disabled and labeled rather than faked. |
| Safe upload path: PHI-pattern filename scan (`scan_text_for_phi`) before decode, non-persistent temp file, `SafeImageDecoder.decode()` for real validation, explicit on-screen rejection message when decoding fails. | `src/mem/app/app.py::safe_process_upload` | Contract SAFETY section: size/safe-decoding limits, no persistence by default, PHI flagging. |
| Persistent banner + sidebar scope footer rendering the project's exact disclaimer text, app/commit version, data-source statement, and "Clinical validation: NOT ESTABLISHED." on every page. | `src/mem/app/app.py::render_disclaimer/render_scope_footer` | Contract SAFETY section: persistent banner, version/scope/uncertainty display on every result. |
| New test file: 13 tests exercising the app's pure logic directly (demo-embedding determinism/separation, the real upload-failure path, the real PHI-flagging path, confirmation that no hardcoded result string exists in the module source, and that the topology/anomaly pages' underlying real computations actually execute and discriminate correctly). | `tests/unit/test_stage10_app.py` (new) | Contract ACCEPTANCE: do not accept an unexecuted/untested app path as validated — this project's own history (8 prior incidents) makes "the code looks right" insufficient. One test (`test_phi_like_filename_is_flagged_before_decode`) initially failed against an assumed-but-wrong PHI pattern; fixed by reading the real `PHI_PATTERNS` regex and using a filename that actually matches it, per contract rule 6 (demonstrate the spec violation before changing a test). |
| New documentation: `docs/AI_ASSISTANCE_DISCLOSURE.md` (disclosure + author review checklist), `docs/INCIDENT_RECOVERY.md` (incident log including the real Stage 4 weights-download incident, plus a general recovery procedure), `docs/MODEL_DATA_CARD.md` (honest card stating no trained model and no real dataset exist). | `docs/*.md` (new) | Contract DOCUMENTATION section's explicit requirements that this project otherwise had no dedicated document for. |

**Not changed:** `README.md`, `docs/CLAIMS.md`, `docs/CLAIM_SCOPE.md`, `docs/COLAB.md`, `docs/DATASETS.md`, `docs/MANUSCRIPT_TEMPLATE.md`, `docs/STAGE0_REPORT.md` — these pre-date this contract's Stage 0 audit, are already reasonably scoped (`MANUSCRIPT_TEMPLATE.md` already correctly states no results exist), and updating their prose (e.g. renaming "MCDS" to "Morphological Diversity Index" throughout `README.md`) is a documentation-consistency cleanup outside this stage's bounded TASK block, flagged below rather than performed. `mem.cli`'s existing fail-closed stubs for `train_detector`/`build_knowledge_graph`/etc. were not touched — the application layer calls the underlying Python modules directly, not through the CLI, consistent with how every prior stage's demo/smoke code has worked.

## 3. Commands actually executed (in order)

```
git log --oneline -3; git status --short                         # confirmed Stage 9 baseline + partial interrupted Stage 10 app.py work, 81 dirty files
PYTHONPATH=src python -m pytest -q                                 # 607 passed, 2 skipped, 0 failed (baseline held)
wc -l src/mem/app/app.py; git diff --stat src/mem/app/app.py       # confirmed substantial pre-existing rewrite (407 insertions/99 deletions)
grep -rn "0.642|MCDS Score|hardcod" src/mem/app/app.py             # confirmed the fabricated string is gone
grep -rn "0.642" src/ scripts/                                      # confirmed no other occurrence anywhere in the codebase
PYTHONPATH=src python -c "import mem.app.app as app; ..."          # imported the module and called _generate_demo_embeddings, TopologyAnalyzer.compute_persistence, compute_morphological_diversity_index directly -- all executed, real, input-dependent output
PYTHONPATH=src python -c "...SafeImageDecoder().decode(corrupt_png)..."   # triggered the real failure path: valid=False, real decode error message
PYTHONPATH=src python -c "...AnomalyDetector(...).fit(...).predict(...)..."  # real Deep SVDD training + scoring; outlier mean 10.50 vs normal mean 0.046
PYTHONPATH=src python -c "...build_fictional_fixture_graph().validate()..." # real KG construction + validation, 8 nodes / 5 edges, zero problems
# wrote tests/unit/test_stage10_app.py
PYTHONPATH=src python -m pytest tests/unit/test_stage10_app.py -q   # 1 failed (bad test assumption about PHI pattern), 12 passed
PYTHONPATH=src python -c "...scan_text_for_phi; inspect PHI_PATTERNS..."  # read the real regex, found a genuinely-matching filename example
PYTHONPATH=src python -m pytest tests/unit/test_stage10_app.py -q   # 13 passed, 0 failed
PYTHONPATH=src python -m pytest -q                                  # final: 620 passed, 2 skipped, 0 failed, 0 collection errors
```

**Streamlit was not launched as a running server, and no screenshot was taken.** This environment has no interactive browser/display attached to this fork's execution context. Per the directive's explicit instruction for exactly this situation, the demonstration above was performed via direct Python calls to the app's own data-loading/rendering/computation functions instead — every number and failure message reported above is real, computed output from the actual functions `app.py`'s Streamlit pages call, not a description of what Streamlit *would* show. `streamlit` (`1.67.0`) is confirmed installed, and `python -m mem.cli --help` style sanity (`import mem.app.app` succeeding without error, including its `streamlit`/`PIL`/`pandas` imports) was verified directly.

## 4. Test results

- **Final full suite: 620 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 9 baseline was 607/2/0/0.)
- **+13 new tests**, all passing, in `tests/unit/test_stage10_app.py`.
- **2 skips unchanged**, both legitimate and unrelated to this stage.
- **No real dataset, checkpoint, or weight file was acquired, downloaded, or used.** Every demonstration in this stage used either synthetic in-memory data generated with a fixed seed, or the explicitly fictional Stage 8 fixture graph.

## 5. Evidence artifact locations

- `docs/stages/STAGE_10_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated.
- `docs/AI_ASSISTANCE_DISCLOSURE.md`, `docs/INCIDENT_RECOVERY.md`, `docs/MODEL_DATA_CARD.md` (new, this stage).
- `tests/unit/test_stage10_app.py` — the new tests are the evidence for the app's real-computation claims above.
- `git status --short` shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **Only 7 of the contract's full preferred page list were built.** "Approved example/synthetic dataset browser," "cell embedding explorer," "population morphology descriptors" (Stage 6's `population.py`), and "detector boxes + crop provenance" display are not present as dedicated pages — the underlying modules exist and are tested (prior stages), but are not wired into this app. Flagged for a future, explicitly-scoped UI-expansion pass, not invented here to pad the page count.
2. **`README.md` and other pre-existing docs still say "MCDS"** rather than the Stage 6-introduced "Morphological Diversity Index" naming; `app.py` itself correctly uses the new name. A documentation-wide rename pass was judged out of this stage's bounded scope (same reasoning as every prior stage's "do not refactor unrelated components").
3. **No Streamlit server was actually launched and no screenshot exists.** The demonstration in section 3 is real but indirect — a human should still run `streamlit run src/mem/app/app.py` locally and look at the actual rendered pages before relying on this report as proof the UI itself (as opposed to its underlying functions) renders correctly.
4. **The real failure path triggered in section 3 was for a corrupt-bytes-with-.png-extension upload only.** Other failure modes the contract's upload-safety requirements imply (oversized file, decompression-bomb image, disallowed format) are covered by `SafeImageDecoder`'s own test suite (prior stages) but were not separately re-triggered through `app.py`'s specific call path in this stage.
5. **A gap was found in `mem.data.privacy.scanner`'s filename-PHI coverage** while writing this stage's PHI test: a filename like `patient_john_smith_dob_1990-01-01.png` — underscore-joined name and date — is **not** flagged by the real `PHI_PATTERNS` regex set (which requires a colon/whitespace-separated `patient:`/`mrn:`-style token, or a `DD-MM-YYYY`/`DD/MM/YY`-style date with 1-2 digit day/month groups). Only a colon-separated ID pattern (e.g. `MRN:A12345`) was confirmed to actually trigger a flag. This is a real, previously-undocumented limitation of the privacy scanner the app's upload path relies on — recorded here and in `KNOWN_ISSUES.md`, not silently worked around by weakening the test to match the gap.
6. **No human has reviewed this stage's changes, or any prior stage's, line-by-line.** See `docs/AI_ASSISTANCE_DISCLOSURE.md`'s required author-review checklist, which is itself unchecked as of this report.

## 7. Stage status

**Research-only application (safety banner, real-module wiring for 7 pages, safe upload path, disabled-feature labeling): SYNTHETIC_VALIDATED.**
**Full contract-preferred page set (dataset browser, embedding explorer, population descriptors, crop-provenance display): NOT_STARTED.**
**Clinical validation (all dimensions): NOT ESTABLISHED — not hedged, not partial, not pending a specific future milestone that would make this different. See the Release Status Matrix below.**

No fabricated test results, screenshots, or demonstration outputs. The one fabrication that existed in this file (`"MCDS Score": "0.642"`) was removed, not extended or disguised — this is the 8th such finding in this project's history (full list in the Project-Wide Integrity Summary below).

## 8. Release Status Matrix

| Dimension | Status | Basis |
|---|---|---|
| 1. Software release readiness | **IMPLEMENTED_UNVERIFIED** (code); **BLOCKED** (as a formal release) | 620 tests pass in the current ambient (non-pinned) Python 3.13.13 environment with all declared heavy dependencies installed. Reproduction in a *clean* environment has not been independently verified by a human (see `AI_ASSISTANCE_DISCLOSURE.md` checklist). No project-scoped virtualenv exists. `ReleaseGateVerifier` (Stage 9) correctly reports `BLOCKED` for the one real pipeline run performed (`scripts/run_research_results.py`), because a synthetic smoke run does not produce the full release-track artifact set it checks for. |
| 2. Dataset readiness | **NOT_STARTED** | No real dataset has been acquired, licensed, or inspected for real label formats, for any of the 9 supported dataset roles. Per-dataset label mapping (`load_labels()`) is a stub returning `{}` everywhere. This is a deliberate contract constraint (no real-data download at any stage), not an oversight. |
| 3. Runtime/GPU validation | **IMPLEMENTED_UNVERIFIED** | All code paths validated on CPU only. `torch` device-capability detection and AMP code exist and are unit-tested (Stage 5) but have never executed on an actual GPU in this environment. The Colab notebooks (Stages 4/9) are written against real APIs and locally smoke-tested on their non-GPU fallback path, but have not been run inside an actual Colab session with a real GPU runtime. |
| 4. Scientific evaluation completeness | **IMPLEMENTED_UNVERIFIED / SYNTHETIC_VALIDATED** (mechanics only) | Of the 7 pre-specified core comparisons in the Stage 9 experiment registry, only 3 were exercised at the pipeline-mechanics level on synthetic data (no scientific conclusion attached to any of them); the other 4 remain honestly `NOT_STARTED`. SupCon's loss mathematics specifically reached **SCIENTIFICALLY_EVALUATED** (verified against an independent float64 reference implementation) — this is the one component in the whole project that earned that status, and it is a mathematical check, not a biological one. |
| 5. Clinical validation | **NOT ESTABLISHED** | No real patient data, no real clinical outcome, no real molecular ground truth, and no regulatory review has ever been part of this project's scope. This status does not change as a function of test-pass counts, code quality, or any synthetic-data result reported anywhere in this repository, and must not be read as "pending" something this project is on track to complete — it is a structural ceiling, not a milestone. |

## 9. Project-Wide Integrity Summary

Across Stages 0-10, this project's own stage-by-stage audit process found and fixed **8 distinct incidents** where code, a test, or a displayed result was fabricated, mocked, or had never actually executed despite appearing functional. This list exists because each stage was explicitly instructed not to trust the stage before it, and because each incident was a real, reproducible defect in this specific codebase — not a hypothetical risk. A human reviewer should treat this list as the primary reason to independently re-verify this project's claims (see `docs/AI_ASSISTANCE_DISCLOSURE.md`), not as proof the process is now exhaustive.

1. **Stage 0 (audit):** the repository's own pre-existing `docs/STAGE0_REPORT.md` (written by an earlier, unrelated AI pass before this contract existed) claimed a Python version and "verified via make smoke" frameworks that were not even installed in the actual environment, and marked itself "COMPLETED." Not trusted; re-audited from scratch.
2. **Stage 3 (preprocessing):** `src/mem/preprocessing/stain/` was a mock subpackage (one function literally commented "Mock transformation for structural demonstration") that silently shadowed the real, complete `stain.py` implementation via Python's package-over-module import resolution — the real Macenko/Reinhard normalizers had never once executed in this project's history. `PreprocessingPipeline.run_qc()` also returned a hardcoded fake QC result consumed by `scripts/run_research_results.py` as real.
3. **Stage 4 (detector):** installing `ultralytics` caused two tests to download real pretrained weights (`yolo11n.pt`) into the repo root — an unauthorized real-weight acquisition, caught and reverted (full incident report: `docs/INCIDENT_RECOVERY.md`).
4. **Stage 5 (representation):** `ViTSmallBackbone`'s patch tokens were never correctly projected for GLA pooling, so ViT+GLA together had never actually executed in this project's history — every prior test used `use_gla=False` or checked metadata only. Separately, `embeddings/calibration.py` held a duplicate `TemperatureScaler` that ignored its inputs and hardcoded `temperature=1.2`, and an `EmbeddingCalibrator.generate_embeddings()` that returned pure `np.random.randn()`.
5. **Stage 6 (topology), first finding:** `TopologyAnalyzer.compute_persistence` misread the real `gudhi` library's tuple shape and had zero test coverage of any kind — a genuine, previously-undetected bug, not a mock.
6. **Stage 6 (topology), second finding:** `TopologyPipeline.analyze`'s exception handler returned a hardcoded fake result (`mcds: 0.75, stable: True`) on *any* failure including a missing dependency — the contract's named-by-example prohibited fallback pattern — plus two "successful"-path metrics (`h1_entropy`, `modularity`) that were themselves hardcoded constants.
7. **Stage 7 (anomaly detection):** `AnomalyEvaluator`'s four core methods (`evaluate`, `fit_threshold`, `plot_roc_curve`, `evaluate_mixtures`) all returned or plotted hardcoded constants unconditionally, with source comments explicitly admitting "MOCK." Separately, the project's "Deep SVDD" detector was structurally a frozen, untrained distance baseline scored against a `torch.randn` random center — never actually trained anywhere in this project's history until this stage fixed it.
8. **Stage 9 (integration) and Stage 10 (application), the same underlying pattern found twice more:** `AblationStudy.run_all()` returned a hardcoded MOCK results table consumed as a real finding by `scripts/run_research_results.py`, which also had fixed "scientific_insight" narrative strings independent of any actual computed outcome; and `app.py`'s `"MCDS Score": "0.642"` display, the subject of this stage's own primary fix.

**Pattern across all 8:** every incident involved either (a) a code path that could not execute because a dependency was absent, with the absence silently converted to a skip rather than a visible blocker, or (b) an exception/fallback path that returned a plausible-looking constant instead of failing closed. No incident involved a subtle numerical error in an otherwise-real computation — every one was a structurally fake or unreachable result. This is consistent with, and was caught *because of*, the contract's repeated instruction to verify execution directly rather than infer it from a passing test suite.

## 10. Next-stage prerequisites

There is no Stage 11. The contract's remaining open items, in priority order for whoever continues this project as a human-led effort:

1. **Human review** per `docs/AI_ASSISTANCE_DISCLOSURE.md`'s checklist — nothing in this repository should be cited in a thesis or manuscript before this happens.
2. **A project-scoped virtualenv pinned to a tested Python version** (3.10 or 3.11, per `pyproject.toml`'s own `requires-python` range) rather than continuing on the ambient, untested Python 3.13.13 this entire project was built against.
3. **Real dataset acquisition**, if and when institutionally authorized and licensed — starting with the per-dataset label-mapping gap (`KNOWN_ISSUES.md` item 17), which blocks essentially every `REAL_DATA_VALIDATION_PENDING` item across every stage.
4. **A consolidated cleanup pass** for the accumulated dead code this project's bounded-scope discipline deliberately left untouched at every stage: empty adapter/governance stub packages (Stage 0), the dead duplicate `reporting/claim_linter.py` (Stage 9), `scripts/run_smoke_test.py`'s multiple broken call sites and pre-existing Windows-console Unicode bug (Stages 8-9), and `src/mem.egg-info/` being tracked in git despite `.gitignore` excluding it (Stage 0).
5. **Expand the application** to cover the contract's full preferred page list (dataset browser, embedding explorer, population descriptors, detector-box/crop-provenance display) once the underlying data exists to populate them meaningfully.

## Disclaimer

Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
