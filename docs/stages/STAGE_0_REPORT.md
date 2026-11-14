# Stage 0 Report: Baseline Audit

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

README.md, pyproject.toml, Makefile, environment.yml, all `requirements*.txt`, the full `src/mem/` package tree (file listing + targeted reads of `__init__.py`, `cli/__init__.py`, `cli/__main__.py`, `__main__.py`, `cli_commands/__init__.py`, `training/trainer.py`, `training/checkpointing.py`, `preprocessing/qc.py`, `detection/patch_extraction.py`, the 3 `claim_linter.py` copies, the `data/governance/*` package), `configs/` (listing), `tests/` (full structure + targeted failure tracebacks), `quality/` (listing), `docs/` (all pre-existing files, including the prior `STAGE0_REPORT.md`), `.gitignore`, `git ls-files` output for the whole repo, and the three attached PPTX files for project background context. Datasets, checkpoints, and embedding arrays were not present and were not read (none exist in this clone).

## 2. What was changed and why

Six documentation files were added under `docs/` (this report plus `PROJECT_STATE.md`, `IMPLEMENTATION_PLAN.md`, `KNOWN_ISSUES.md`, `DECISIONS.md`, `HANDOFF.md`) to record the audited baseline. **No source file under `src/`, `tests/`, or `configs/` was modified.** No blocking import/collection/syntax/entry-point defect was found that required a code change: the only test-collection failures trace to missing optional heavy dependencies (`torch`, `cv2`), which is an environment condition excluded from this stage's scope, not a code defect. `typer` and `rich` — small CLI-support packages the repo's own `requirements-stage0.txt` designates for this exact purpose — were installed into the ambient Python so that `import mem.cli`, `python -m mem.cli --help`, and `pytest` could run at all; this is recorded as an environment action, not a code change.

## 3. Commands actually executed

See `docs/HANDOFF.md` → "Commands actually run" for the exact, ordered list. Summary: git clone + log/status; Python/pip version and package inventory; `import mem` and `import mem.cli` checks (before/after installing `typer`/`rich`); `python -m mem.cli --help`; `pytest --collect-only -q`; full `pytest -q` with the 6 dependency-blocked files excluded; `git ls-files` + size/extension scans for committed data/secrets; `git check-ignore` on `src/mem.egg-info`; targeted `grep`/`diff` for the specific risks named in the contract (future-import placement, `MEMTrainer` alias, checkpoint save/resume wiring, duplicate `claim_linter.py`/governance modules).

## 4. Tests passed, failed, skipped, and not executed

- 214 tests collected; 6 collection errors (`ModuleNotFoundError: torch` ×2, `ModuleNotFoundError: cv2` ×4) — environment-expected, see `KNOWN_ISSUES.md`.
- Of the remaining tests: **196 passed, 17 failed, 12 skipped.**
- 17 failures all trace to one root cause: `src/mem/preprocessing/qc.py::compute_blur_score`'s cv2-absent fallback calls `np.gradient` on a 3-channel array and unpacks it as if it returned 2 arrays, raising `ValueError`. This cascades into `test_qc.py`, `test_patch_extraction.py`, `test_patch_split_integrity.py`, `test_patch_path_security.py`, `test_stage3_mock_pipeline.py`.
- Not executed at all: anything requiring `torch`, `ultralytics`, `gudhi`, `umap-learn`, `hdbscan`, `streamlit` (detector real-backend tests, representation learning, topology, most anomaly detection, the demo app) — excluded by explicit instruction not to install heavy ML dependencies in this stage.
- Skip reasons for the 12 skipped tests were not individually itemized in this pass (recommend `pytest -rs` to capture explicitly in Stage 1).

## 5. Evidence artifact locations

All evidence is the command transcript captured in this session and summarized in `docs/HANDOFF.md`; no separate run-manifest/log files were generated (none were requested, and generating a formal run-manifest artifact is itself one of the Stage-1 "Shared Contracts" deliverables, not a Stage 0 one). `docs/KNOWN_ISSUES.md` records exact file paths and line references (e.g., `qc.py:103/112`, `trainer.py:326`, `run_manifest.py:21`) for every finding so it can be independently re-verified.

## 6. Known limitations and residual risks

- All testing was CPU-only with a minimal dependency set; the project's primary scientific modules (detection, representation learning, topology, anomaly detection) are entirely unexercised in this environment and remain `IMPLEMENTED_UNVERIFIED` or `NOT_STARTED` from an execution standpoint.
- The ambient Python (3.13.13) exceeds the project's stated tested range (3.10–3.11); no incompatibility was observed in what was run, but this is not proof of compatibility for the untested majority of the codebase.
- A real implementation bug (QC fallback) and several dead/duplicate-code findings are documented but intentionally not fixed, per the Stage 0 scope boundary — see `DECISIONS.md` for the reasoning on each.
- The prior `docs/STAGE0_REPORT.md`'s claims (different Python version, frameworks "verified" that aren't installed here, "Status: COMPLETED") could not be reproduced and are flagged as unverified, not corrected or deleted.
- No dataset was acquired or inspected (none exist in the clone, and acquisition was explicitly out of scope); all "real-data evidence" column entries in `IMPLEMENTATION_PLAN.md` are therefore "No" by design at this stage.

## 7. Stage status

**Stage 0: `IMPLEMENTED_UNVERIFIED` → baseline audit itself is `SYNTHETIC_VALIDATED`** (the audit's own claims — imports work, CLI works, 196/213 collectible tests pass — are directly reproduced by the commands above, on synthetic/no-data fixtures only). No component in the broader project reaches `REAL_DATA_VALIDATED` or `SCIENTIFICALLY_EVALUATED` in this stage; see the per-component matrix in `docs/IMPLEMENTATION_PLAN.md`. Nothing is `BLOCKED` at the baseline level — the repo does import and its CLI does run.

## 8. Exact next-stage prerequisites

Before Stage 1 ("Environment & Shared Contracts") begins:
1. Decide on and set up a dedicated project virtualenv with a Python version actually within the declared supported range (3.10 or 3.11), rather than continuing to rely on the ambient 3.13.13 system Python.
2. Decide what to do with the duplicate/dead code identified (`src/mem/data/governance/*`, the orphaned `src/mem/reporting/claim_linter.py`, the stray `cli_commands` stub, the tracked `src/mem.egg-info/`) — this audit intentionally made no changes to any of these.
3. Decide whether the `compute_blur_score` fallback bug should be fixed before or as part of the "Dataset layer" / "Preprocessing" stage work, since several leakage/security/patch-extraction tests depend on it.
4. Acknowledge that no stage past this one may claim "verified"/"completed" status without an actual reproduced command transcript, consistent with what this audit found wrong in the pre-existing `STAGE0_REPORT.md`.

**Do not begin Stage 1 automatically. This report stops here, per instruction.**
