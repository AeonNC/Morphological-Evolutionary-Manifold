# Stage 2 Report: Dataset Layer (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_1_REPORT.md`, `docs/HANDOFF.md` (Stage 1 baseline and its deferred items).
- `src/mem/data/` in full: `adapters.py` (real, imported adapter registry for 9 dataset roles), `adapters/` subpackage (1 real file — `txl_pbc.py` — plus 6 empty 0-line stubs), `manifest.py`, `source_metadata.py`, `duplicates.py`, `fingerprint.py`, `label_schema.py`, `synthetic.py`, `samplers.py`, `collate.py`, `audit.py` (0-line stub), `validator.py` (0-line stub), `schemas.py` (0-line stub), `governance/` subpackage (5 of 6 files 0-line stubs, confirmed dead per Stage 0).
- `src/mem/governance/split_lock.py`, `provenance.py`, `leakage.py`, `__init__.py`.
- `src/mem/data/splitting/split_lock.py`, and its one caller `src/mem/detection/pipeline.py`.
- Every importer of the three `SplitLock`-named classes (`grep -rn` across `src/` and `tests/`), to determine actual canonical usage before deciding which to keep.
- `tests/redteam/test_data_governance.py`, `tests/leakage/*`, `tests/unit/test_provenance.py`, `tests/integration/test_provenance_to_lock.py` (to confirm what API surface had to stay compatible).
- `src/mem/constants.py::PROTECTED_SPLIT_HIERARCHY`.

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| Added `build_connected_groups` (true union-find across **all** protected fields); rewrote `create_group_aware_split` to assign one split per connected component instead of per single highest-precedence field; rewrote `verify_split_integrity` to delegate to shared detection logic | `src/mem/governance/split_lock.py` | Core contract risk ("Do not choose only one grouping column and ignore the others") was real: a record linked to different groups through *different* protected fields could previously be assigned a split satisfying one relationship while violating another. |
| Extracted `find_split_overlaps` as the one shared detection routine; `audit_protected_group_overlap` now calls it | `src/mem/governance/leakage.py` | So `verify_split_integrity`, `ManifestLeakageGuard.verify_no_leakage`, and `audit_protected_group_overlap` cannot silently diverge in what counts as an overlap. |
| Renamed `data/splitting/split_lock.py`'s `SplitLock` → `ManifestLeakageGuard`; its `verify_no_leakage` now calls `find_split_overlaps` instead of its own independent per-column `groupby().nunique()` scan; updated its one call site | `src/mem/data/splitting/split_lock.py`, `src/mem/detection/pipeline.py` | Resolves the Stage 1-flagged `SplitLock` naming collision; the class has a genuinely distinct (DataFrame-oriented) purpose from the canonical `SplitLock`, so it was renamed, not deleted. |
| Collapsed `governance/provenance.py`'s third, fully duplicate `SplitLock` dataclass to a one-line re-export of the canonical class | `src/mem/governance/provenance.py` | It was identical in every field except missing `schema_version` — a pure duplicate with zero distinct behavior, confirmed by diff. |
| Exported `build_connected_groups`/`find_split_overlaps` from `governance/__init__.py` | `src/mem/governance/__init__.py` | Consistency with the rest of the public governance API. |
| Added `compute_pixel_hash`/`find_pixel_duplicates` (canonical decoded-RGB-pixel hash, distinct from file SHA-256); updated `assign_duplicate_clusters`/`scan_directory`/`get_summary` to include the new signal; added module docstring documenting what each of the three signals does/does not catch | `src/mem/data/duplicates.py` | Contract's DUPLICATE CONTROL section explicitly requires this second signal ("same pixels, different encoding") in addition to file hash and perceptual similarity. |
| Added `schema_version` field to `ManifestRecord`; added `ManifestBuilder.load_json()` that enforces it via the existing `check_schema_version` | `src/mem/data/manifest.py` | KNOWN_ISSUES #11 follow-up: the master-manifest artifact itself had no schema version. |
| New module: `validate_membership`, `validate_unknown_record_id`, `check_label_promotion_risk`, `flag_missing_group_metadata` | `src/mem/data/validator.py` (was a 0-line stub) | Contract's LEAKAGE GUARDS section ("a caller-provided split string is insufficient"), patient-to-cell label-promotion risk, and missing-group-metadata reduced-assurance status. |
| New module: `AuditSummary` dataclass + `generate_audit_summary()` | `src/mem/data/audit.py` (was a 0-line stub) | Contract's required "audit summary" artifact, aggregating the other checks. |
| 19 new tests covering transitive leakage, same-image-different-identity, conflicting duplicate labels, label promotion, membership validation, post-lock mutation, missing group metadata, audit summary | `tests/leakage/test_split_construction.py` (new file) | Directly implements the contract's Stage 2 TESTS list. |
| 3 new tests for `ManifestRecord` schema versioning (round-trip, missing version, unknown version) | `tests/unit/test_schema_versioning.py` (extended) | Parallels the existing `RunManifest`/`SplitLock` coverage for the newly-versioned `ManifestRecord`. |

**Not changed:** any per-dataset adapter's label-mapping logic (`load_labels()` still returns `{}` everywhere in `adapters.py`); the dead `adapters/*.py` stub package; the dead `data/governance/*` stub package; `requirements_current.txt`; tracked `src/mem.egg-info/`; anything in `detection/`, `preprocessing/stain/`, `representation/`, `topology/`, `anomaly/`, `knowledge_graph/`, `training/`, `app/` beyond the single import-path change in `detection/pipeline.py` needed for the SplitLock rename.

## 3. Commands actually executed (in order)

```
git log --oneline -5
git status --short
find src/mem/data -type f -name "*.py" | sort
grep -n "class SplitLock" -r src/mem
grep -rn "from mem.governance.provenance|data.splitting.split_lock|governance.split_lock" --include="*.py" src tests
wc -l src/mem/data/*.py src/mem/data/adapters/*.py src/mem/data/governance/*.py src/mem/data/privacy/*.py
PYTHONPATH=src python -m pytest -q                      # checkpoint after SplitLock resolution: 245 passed, 0 failed, 17 skipped
PYTHONPATH=src python -m pytest -q                      # checkpoint after manifest schema version: 245 passed, 0 failed, 17 skipped
PYTHONPATH=src python -m pytest tests/leakage/test_split_construction.py -q   # 19 passed
PYTHONPATH=src python -m pytest -q                       # final: 267 passed, 0 failed, 17 skipped, 0 collection errors
PYTHONPATH=src python -m mem.cli --help                  # exit 0
python -c "import tomllib; tomllib.load(open('pyproject.toml','rb'))"   # pyproject.toml still valid
```

## 4. Test results

- **Final full suite: 267 passed, 0 failed, 17 skipped, 0 collection errors.** (Stage 1 baseline was 245/0/17/0.)
- **+22 new tests**, all passing: 19 in `tests/leakage/test_split_construction.py`, 3 in `tests/unit/test_schema_versioning.py` (`TestManifestRecordSchemaVersion`).
- **17 skips unchanged**, all legitimate `pytest.importorskip`/`skipif` for `torch`/`cv2`, still not installed in this environment (no heavy ML dependency installs this stage either, per the contract's explicit prohibition).
- **Not executed:** anything requiring `torch`, `ultralytics`, `gudhi`, `umap-learn`, `hdbscan`, or `streamlit`. Unchanged from Stage 0/1.
- **No real dataset was acquired or read.** Every test above uses synthetic fixtures: in-memory record dicts, and small PIL-generated images created inline in the test file (`Image.new(...)`), never real microscopy images.

## 5. Evidence artifact locations

- `docs/stages/STAGE_2_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 2 sections.
- `tests/leakage/test_split_construction.py`, `tests/unit/test_schema_versioning.py` (extended) — the new tests themselves are the evidence; no separate run manifest/log artifact was produced (no CLI command was added to run this check as a pipeline step — see Known Limitations).
- `git status --short` in the working tree shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **Per-dataset label mapping is not implemented.** `adapters.py`'s `load_labels()` returns `{}` for every one of the 9 dataset roles. The contract's ADAPTER RULES (reviewed/versioned label mapping, reject-unknown-rather-than-default-negative, patient-vs-cell-level distinction) are designed but not built, because doing so properly requires inspecting each dataset's actual native label format, and no real data was downloaded (explicitly prohibited). Status: **IMPLEMENTED_UNVERIFIED**.
2. **No real dataset access was obtained.** All split-construction, leakage-guard, and duplicate-control work is validated against synthetic fixtures only. Status: **REAL_DATA_VALIDATION_PENDING** for every dataset role, per the contract's own instruction for exactly this situation.
3. **`generate_audit_summary` is not wired into any pipeline or CLI command.** It exists and is tested as a standalone function; nothing calls it automatically today.
4. **Near-duplicate detection remains O(n²)** pairwise Hamming-distance comparison — fine for the small fixtures tested here, unverified at real-dataset scale.
5. **The connected-component split-construction fix changes behavior only for multi-field-linked records.** Every pre-existing test exercising `create_group_aware_split`/`verify_split_integrity` (`tests/redteam/test_data_governance.py::TestSplitLock`, `tests/leakage/test_split_overlap.py`) still passes unchanged, confirming the fix is behavior-preserving for single-field cases; the new multi-field/transitive behavior is covered only by the new tests added this stage.
6. **Dead code from Stage 0 (6 empty adapter stubs in `adapters/`, 5 empty files in `data/governance/`) was left untouched** — deleting them is a cleanup decision, not a Stage 2 TASK-block requirement, and the directive explicitly scoped this fork to the dataset-layer TASK block only.
7. No project-scoped virtualenv was created; this stage ran against the same ambient Python 3.13.13 as Stage 0/1 (noted, not newly introduced).

## 7. Stage status

**Dataset-layer split construction, leakage guards, and duplicate control: SYNTHETIC_VALIDATED.**
**Per-dataset adapters/label mapping: IMPLEMENTED_UNVERIFIED.**
**Overall dataset layer (real-data dimension): REAL_DATA_VALIDATION_PENDING.**

No fabricated test results, metrics, or dataset statistics. No AI-generated approval was substituted for a human one anywhere in this stage's work.

## 8. Next-stage prerequisites

For Stage 3 (preprocessing: stain normalization, QC, augmentation) to build on this cleanly:

1. The dataset layer's split-construction/leakage-guard primitives (`build_connected_groups`, `find_split_overlaps`, `validate_membership`) are stable and tested — Stage 3's `FitGuard`/stain-reference-selection logic can depend on them without further dataset-layer changes.
2. `ManifestRecord` now has `schema_version`; any Stage 3 code that reads/writes manifest JSON should use `ManifestBuilder.load_json()` rather than raw `json.load`, to inherit the version check.
3. Per-dataset label mapping (KNOWN_ISSUES #17) is **not** a Stage 3 prerequisite — Stage 3 operates on images/manifests generically, not on dataset-specific labels — but is flagged for whichever stage first needs real per-cell labels.
4. `preprocessing/stain/normalizer.py`'s eager `cv2` import (KNOWN_ISSUES #3) remains open and is explicitly Stage 3's own scope to fix, not inherited as a blocker from here.
