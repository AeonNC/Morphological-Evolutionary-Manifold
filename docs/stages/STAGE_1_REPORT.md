# Stage 1 Report — Environment & Shared Contracts (Foundation)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

**Date:** 2026-11-11
**Starting point:** `docs/stages/STAGE_0_REPORT.md` + `docs/HANDOFF.md`, commit `ba27461` + Stage 0's doc-only additions (no source changes). Working tree was clean of source edits at the start of this stage.
**Scope:** The "Stage 1: Environment & Shared Contracts" TASK block of the Shared Project Contract — environment policy, typed shared-contract schema versions, security controls, privacy, governance gate integrity, and the stage's required negative-test categories. No training, no data download, no detector/stain/trainer rewrites, no regeneration.

## 1. What was inspected

- `pyproject.toml`, `requirements*.txt`, `environment.yml` (dependency/version policy).
- Full `src/mem` tree listing to find what already existed before writing anything new — discovered substantial pre-existing `security/`, `privacy/`, `governance/` packages and typed records (`data/manifest.py`, `data/source_metadata.py`, `governance/run_manifest.py`, `governance/split_lock.py`, `embeddings/schema.py`, `knowledge_graph/schema.py`) that Stage 0's file listing had already surfaced but not exercised individually.
- `tests/security/*`, `tests/privacy/*`, `tests/unit/test_governance.py`, `test_run_manifest.py`, `test_provenance.py`, `test_artifact_inventory.py`, `test_privacy_scanner.py`, `test_claim_linter.py`, `tests/redteam/test_data_governance.py`, `test_claims.py`, `test_stage0_redteam.py` — ran these first to establish exactly which Stage-1-relevant controls already had test coverage before adding anything new.
- `src/mem/governance/gates.py`, `mechanical_gates.py` — read in full to check the contract's named risk ("governance status cannot be changed to approved merely by constructing a JSON field") against actual code, not just by name.
- `src/mem/preprocessing/qc.py` — re-read the Stage-0-documented blur-score bug before deciding whether fixing it was in scope.
- `src/mem/cli/__init__.py`, `cli/common.py` — to find the existing command-registration pattern before adding `env-preflight`.

## 2. What was changed and why

All changes are additive or bug-fixes to code paths the contract explicitly names for this stage; nothing in `trainer.py`, `models/`, `topology/`, `anomaly/`, `knowledge_graph/`, or the Streamlit app was touched.

| Change | File(s) | Why |
|---|---|---|
| Lazy `torch` import | `governance/run_manifest.py` | Top-level `import torch` broke `tests/unit/test_run_manifest.py` collection with no torch installed — a governance/provenance module should not require a heavy ML dependency to report "what ran." Contract-named risk, directly in Stage 1's own named shared contract. |
| Fixed no-cv2 QC fallback | `preprocessing/qc.py` (`compute_blur_score`, `compute_focus_score`, new `_to_luma()` helper) | Pre-documented Stage-0 bug (`np.gradient` on a 3-channel array unpacked as 2 values). Fixing it was explicitly authorized *only* because it was blocking all 3 of Stage 1's own required path-traversal security tests (`tests/security/test_patch_path_security.py`). Not a Stage-3 scope violation: the fix is 6 lines, doesn't touch stain normalization or any Stage-3-exclusive logic. |
| `pytest.importorskip` guards | `tests/leakage/test_preprocessing_fit_guard.py`, `tests/redteam/test_image_redteam.py`, `tests/redteam/test_preprocessing_redteam.py`, `tests/unit/test_stain.py`, `tests/edge_cases/test_detection_robustness.py` | These 5 files hard-failed test *collection* (not graceful skip) when `cv2`/`torch`/`ultralytics` were absent, unlike 9 other test files in the same repo that already use this pattern correctly. Test-only fix; does not touch `stain/normalizer.py` or `detection/yolo.py` themselves (Stage 3/4 scope). |
| Dependency groups + Python range | `pyproject.toml` | Contract requires "separate dependency groups for core, detection, representation, topology, application, and development" and "a supported Python range based on packages actually tested." Added `dependencies` (core) + 5 named extras + `all`; narrowed `requires-python` from unbounded `>=3.10` to `>=3.10,<3.12` to match the pre-existing classifiers. |
| `mem env-preflight` CLI command | `cli/__init__.py`, new `governance/environment.py` | Contract explicitly requires "Add an environment-preflight command"; none existed. Reports Python/platform + per-group importability via `find_spec` (never imports the heavy package itself); exits 1 only on a missing *core* dep (or, with `--strict`, an out-of-range Python version). |
| Schema versioning | New `governance/schema_versioning.py`; `governance/run_manifest.py`, `governance/split_lock.py` | Contract requires "schema versions and explicit nulls" for shared contracts and an "unknown schema version" test. Added a shared `check_schema_version()` helper and a `schema_version` field + load-time validation to the two contracts the contract names explicitly by example. No existing persisted fixtures broke (none exist anywhere in the repo — gate/manifest/split-lock JSON is only ever produced at runtime under gitignored `outputs/`). |
| Gate-promotion human-approval requirement | `governance/gates.py` | The contract's single most specific Stage 1 acceptance criterion: "Governance status cannot be changed to approved merely by constructing a JSON field." The pre-existing `verify_gate()` did exactly that (`{"status": "PASS"}` alone was sufficient). Now requires a `human_approval` object with a non-empty `approved_by` that does not name an AI/automated actor, plus `approved_at`. |
| New tests | `tests/unit/test_environment_preflight.py`, `test_schema_versioning.py`, `test_gate_promotion.py`, `tests/security/test_log_redaction.py` | Cover the Stage 1 contract's required test list: missing optional dependency, unknown schema version, invalid gate promotion, secret redaction (log output specifically — PHI/text redaction was already covered by `tests/privacy/test_privacy_scan.py`). |

**Not changed** (deliberately, with reasoning in `docs/DECISIONS.md` and `docs/KNOWN_ISSUES.md`): `preprocessing/stain/normalizer.py`'s top-level `cv2` import, `detection/yolo.py`'s eager `torch`/`ultralytics` imports, the two divergent `SplitLock` classes, `requirements_current.txt`, tracked `src/mem.egg-info/`, the dead `data/governance/` stub package, duplicate `claim_linter.py` files.

## 3. Commands actually executed (exact, in order)

```
git log --oneline -5 ; git status --short ; python --version
find src/mem -type f -name "*.py" | sort          # module inventory
find tests -type f -name "*.py" | sort            # test inventory
PYTHONPATH=src python -m pytest tests/security tests/privacy tests/unit/test_governance.py \
  tests/unit/test_run_manifest.py tests/unit/test_provenance.py tests/unit/test_artifact_inventory.py \
  tests/unit/test_privacy_scanner.py tests/unit/test_claim_linter.py tests/redteam/test_data_governance.py \
  tests/redteam/test_claims.py tests/redteam/test_stage0_redteam.py -q -rs
  # -> 1 collection error (run_manifest.py: torch), 96 collected otherwise
# [fixed run_manifest.py torch import]
PYTHONPATH=src python -m pytest tests/security tests/privacy ... (same set)   # -> 98 passed, 3 failed (QC bug)
PYTHONPATH=src python -m pytest tests/security tests/privacy tests/unit/test_qc.py -q
  # -> 4 failed (3 security + 1 test_qc), traced to compute_blur_score
grep -n "cv2" src/mem/preprocessing/qc.py          # located compute_focus_score, same bug
# [fixed qc.py compute_blur_score + compute_focus_score]
PYTHONPATH=src python -m pytest tests/security tests/privacy tests/unit/test_qc.py -q
  # -> 22 passed, 0 failed
PYTHONPATH=src python -m pytest -q -rs             # whole suite -> 5 collection errors (cv2/torch), 11 skipped
PYTHONPATH=src python -m pytest tests/edge_cases/test_detection_robustness.py --collect-only -q
  # [added pytest.importorskip to 5 test files]
PYTHONPATH=src python -m pytest -q -rs             # whole suite -> 218 passed, 17 skipped, 0 errors, 0 failed
python -c "import tomllib; tomllib.load(open('pyproject.toml','rb')); print('TOML OK')"   # after pyproject.toml edit
PYTHONPATH=src python -m mem.cli env-preflight
PYTHONPATH=src python -m mem.cli env-preflight --strict
PYTHONPATH=src python -m pytest tests/unit/test_environment_preflight.py -q               # -> 5 passed
PYTHONPATH=src python -m pytest tests/unit/test_run_manifest.py tests/unit/test_provenance.py \
  tests/integration/test_provenance_to_lock.py tests/redteam/test_data_governance.py -q    # -> 44 passed (after schema versioning)
PYTHONPATH=src python -m pytest tests/unit/test_schema_versioning.py -q                    # -> 11 passed
PYTHONPATH=src python -m pytest tests/unit/test_gate_promotion.py tests/unit/test_governance.py -q  # -> 12 passed
PYTHONPATH=src python -m pytest tests/security/test_log_redaction.py -q                    # -> 5 passed
PYTHONPATH=src python -m pytest -q                 # final whole-suite run -> 245 passed, 17 skipped, 0 failed
PYTHONPATH=src python -m mem.cli --help            # -> 33 commands, exit 0
PYTHONPATH=src python -c "import mem; print(mem.__version__)"   # -> 0.1.0
git status --short                                 # final diff listing
```

## 4. Tests passed / failed / skipped / not executed

- **Final full suite:** `245 passed, 0 failed, 17 skipped, 0 collection errors` (`pytest -q`, CPU-only, `PYTHONPATH=src`, no `torch`/`cv2`/`ultralytics`/`gudhi`/`umap`/`hdbscan`/`streamlit` installed — same constraint as Stage 0).
- **Skipped (17), all legitimate, by design:** 11 pre-existing (`pytest.importorskip`/`skipif` for torch) + 6 newly-guarded (`test_detection_robustness.py`, `test_preprocessing_fit_guard.py`, `test_image_redteam.py`, `test_preprocessing_redteam.py`, `test_stain.py` for cv2/torch — one file, `test_image_redteam.py`, has an internal numpy-skip in addition). Exact names are in the pytest `-rs` output; also reproducible via the command list above.
- **Not executed at all:** anything requiring `torch`, `ultralytics`, `gudhi`, `umap-learn`, `hdbscan`, or `streamlit` — unchanged from Stage 0; still an explicit scope boundary (no heavy installs this stage either).
- **New tests added this stage:** 5 (`test_environment_preflight.py`) + 11 (`test_schema_versioning.py`) + 6 (`test_gate_promotion.py`) + 5 (`test_log_redaction.py`) = **27 new tests**, all passing.

## 5. Evidence artifact locations

- Updated: `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md`.
- New: `docs/stages/STAGE_1_REPORT.md` (this file).
- No `outputs/` run artifacts were produced — this stage did not execute any `mem` pipeline command that writes to `outputs/` (gate files, run manifests), only unit/integration tests using `tmp_path` fixtures and the two `env-preflight` CLI invocations above (console output only, not persisted).

## 6. Known limitations and residual risks

- Ambient environment is still Python 3.13.13, outside the newly-declared `<3.12` range; `env-preflight` (non-strict) still reports PASS because every core dependency happens to be present — this is intentional (see `DECISIONS.md`) but means the policy is enforced only when `--strict` is actually used (e.g., in CI).
- Schema versioning was added to 2 of the ~6 named shared contracts (`RunManifest`, `SplitLock`); the rest (`ManifestRecord`, `SourceMetadata`, embeddings schema, knowledge-graph schema) remain unversioned — documented as a follow-up, not silently dropped.
- The `human_approval` requirement on gates has zero real-world exercise yet — no gate files have ever been produced by an actual `mem` run in this environment (would require the heavy pipeline stages). The negative-test coverage in `test_gate_promotion.py` is synthetic (hand-constructed JSON), not an end-to-end `mem verify-release` run against a real pipeline's output.
- Two divergent `SplitLock` implementations still coexist (`governance/split_lock.py` vs. `data/splitting/split_lock.py`); only the former got schema versioning. Reconciling them needs a design decision outside this stage's bounded scope.
- `requirements_current.txt` and tracked `mem.egg-info/` remain uncleaned (deletion needs explicit user authorization, not granted in this stage).
- No heavy-dependency installation was attempted, so none of the `detection`/`representation`/`topology`/`application` extras in the new `pyproject.toml` have actually been exercised by `pip install`. They are declared based on the pre-existing `requirements.txt` groupings, not independently re-verified.

## 7. Stage status (per the contract's status model)

- **Environment policy (dependency groups, Python range, `env-preflight`):** `SYNTHETIC_VALIDATED` — implemented and exercised by both manual CLI runs and 5 new automated tests; not yet exercised in a clean, newly-created venv (only in the pre-existing ambient environment).
- **Shared contracts / schema versioning:** `SYNTHETIC_VALIDATED` for `RunManifest` and `SplitLock` specifically; `NOT_STARTED` for the remaining named contracts (`ManifestRecord`, `SourceMetadata`, embeddings/KG schemas).
- **Security controls (path traversal, unsafe archive, secret redaction, missing-optional-dependency):** `SYNTHETIC_VALIDATED` — all required negative-test categories now have passing coverage on synthetic/in-memory data.
- **Privacy (PHI/text redaction, scanning):** unchanged from Stage 0 — already `SYNTHETIC_VALIDATED` (pre-existing `tests/privacy/test_privacy_scan.py`, `tests/unit/test_privacy_scanner.py`), confirmed still passing.
- **Governance gate-promotion integrity:** `SYNTHETIC_VALIDATED` — the specific attack (bare `{"status":"PASS"}`) is now blocked and tested; **not yet exercised end-to-end** against a real pipeline-produced gate file (`IMPLEMENTED_UNVERIFIED` for the end-to-end path).
- **Overall Stage 1 status: `SYNTHETIC_VALIDATED`** for everything explicitly in scope, with the specific open items above honestly carried forward rather than marked complete.

## 8. Exact next-stage prerequisites

Before Stage 2 ("dataset layer") work begins:

1. No hard blocker exists — the baseline (245 passed / 0 failed / 0 collection errors) is clean and importable without any heavy dependency, satisfying this stage's acceptance criteria.
2. Recommended but not required before Stage 2: resolve the `requirements_current.txt` / `mem.egg-info/` cleanup decisions (needs explicit user/team authorization to delete tracked files — not this agent's call).
3. Recommended but not required before Stage 2: a real project-scoped virtualenv pinned to Python 3.10 or 3.11, rather than continuing to rely on the shared ambient Python 3.13.13 — Stage 2's dataset adapters will be easier to validate end-to-end in an isolated environment.
4. Stage 2 should be aware that `ManifestRecord` and `SourceMetadata` (both central to the dataset layer) do **not** yet have `schema_version` fields — if Stage 2 starts persisting real manifest/source-metadata records, it should either apply the same `check_schema_version` pattern itself or explicitly flag the gap again rather than assume it was closed here.

**Do not begin Stage 2 automatically — this report stops here, per instruction.**
