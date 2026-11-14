# Stage 6 Report: Population-Level Morphology Analysis (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_5_REPORT.md`, `docs/HANDOFF.md` (Stage 5 baseline: 463 passed / 2 skipped / 0 failed / 0 collection errors, `torch`/`ultralytics`/`timm` installed CPU-only; patient/sample-level embedding aggregation flagged as not existing anywhere and left for this stage to build fresh).
- `src/mem/topology/` in full: `analyzer.py` (49 lines), `metrics.py` (31 lines), `pipeline.py` (82 lines), `stability.py` (32 lines), `__init__.py` (1 line, empty).
- Every importer of `mem.topology.*` (`grep -rln`) across `src/`, `tests/`, `scripts/`: `src/mem/app/app.py` (import + a hardcoded, unrelated `st.metric` display), `scripts/run_research_results.py` (`TopologyPipeline`), `scripts/run_smoke_test.py` (`TopologyAnalyzer`, `compute_persistence_entropy`, `compute_mcds`).
- `tests/` for any existing topology-related test file (`find tests -iname "*topology*" -o -iname "*diversity*" -o -iname "*mcds*"`) — **none found**.
- Whether `gudhi` (the one hard dependency of `analyzer.py`) was installed (`python -c "import gudhi"`) — **not installed**, and not previously installed at any point in this project's audited history per Stage 0-5's own environment logs.
- `src/mem/preprocessing/fit_guard.py` (`FitGuard`, confirmed generic/reusable, not stain-specific) and `src/mem/data/validator.py` (`validate_membership`) for the "fit scaling/PCA on train only" requirement.
- `src/mem/embeddings/schema.py` (`EmbeddingRecord`'s field set: `patient_id`/`subject_id`/`specimen_id`/`slide_id`/`field_id`/`cell_id`/`split`/`embedding_vector`/`quality_status`/`dataset_name`) and `src/mem/embeddings/storage.py` (`load_embeddings`'s actual return shape: raw NPZ arrays, no per-record metadata — metadata lives separately in `metadata.jsonl`) to determine how population grouping should consume embedding data without assuming a specific loading path.
- `configs/base.yaml` existence (confirmed present; `TopologyPipeline.__init__`'s `config_path` parameter is stored but never actually read by any method — pre-existing, not touched, noted below).

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| **Real bug found and fixed: `compute_persistence` had never been exercised with `gudhi` installed, and was confirmed genuinely broken.** Rewrote to return a `PersistenceResult` dataclass with diagrams correctly separated per homology dimension, the always-present essential (infinite-death) H0 interval tracked in `essential_counts` (never silently dropped, never conflated with a finite-lifetime value), and the actual distance metric + filtration-max recorded. | `src/mem/topology/analyzer.py` | `gudhi`'s `simplex_tree.persistence()` returns `(dimension, (birth, death))` tuples; the old code did `for b, d in persistence: if d != float('inf')`, unpacking `b = dimension` (an int) and `d = (birth, death)` (a tuple) — `births` ended up holding dimension labels, `deaths` ended up holding interval tuples, and the "filter infinite deaths" check (`tuple != float('inf')`) was unconditionally true. Confirmed via a direct `gudhi` call (`import gudhi as gd; ...; st.persistence()`) before touching the code, and confirmed no test anywhere in the project's history had ever called this function with `gudhi` actually installed — this was not a dependency-absence skip, it was simply never covered at all. |
| Replaced `compute_betti_curve`'s own-labeled `# Mock` connected-components approximation (`np.argmax(adj, axis=0)`, which does not correctly count connected components) with a real `scipy.sparse.csgraph.connected_components` call | `src/mem/topology/analyzer.py` | Contract requires a real Betti-0 curve, and the existing code's comment already admitted it was not one. |
| Rewrote `TopologyPipeline.analyze` to (a) fail closed (`{"status": "FAILED", "error": str(exc)}`, no numbers) on any exception instead of returning a hardcoded `{"mcds": 0.75, ...}` fallback, (b) compute real `h1_entropy` from the actual H1 diagram instead of a hardcoded `0.5`, (c) compute real graph "modularity" via a new `compute_knn_graph_modularity` instead of a hardcoded `0.6`, (d) record `essential_counts`/`distance_metric`/`filtration_max`/subsampling warnings/runtime | `src/mem/topology/pipeline.py` | The old `except Exception` handler was a textbook instance of the contract's prohibited "fake result fallback" (rule 13) — it would have silently activated on the mere absence of `gudhi` (not installed until this stage) and returned a plausible-looking, indistinguishable-from-real result. Two of the "successful"-path metrics were also hardcoded constants regardless of input, independent of whether the exception path ever fired. |
| Added `compute_knn_graph_modularity` (real `networkx.algorithms.community.greedy_modularity_communities` + `modularity` over a kNN graph) | `src/mem/topology/metrics.py` | Replaces the hardcoded `0.6` with an actual, data-dependent computation; verified to score meaningfully higher on two well-separated synthetic clusters than on one homogeneous cluster (`tests/unit/test_stage6_topology.py::test_knn_graph_modularity_is_a_real_computation_not_a_constant`). |
| Renamed `compute_mcds` → `compute_morphological_diversity_index`, returning a `DiversityIndexResult` dataclass (`total`, `components` reported individually, `weights`, `disclaimer`); kept `compute_mcds` as a `DeprecationWarning`-emitting alias | `src/mem/topology/metrics.py` | Contract's DIVERSITY SCORE section: "use a neutral canonical internal name... If project terminology retains MCDS, attach: 'Exploratory morphology-derived proxy; not molecularly validated.'" and "report components individually." The alias avoids an unnecessary breaking change for `scripts/run_smoke_test.py`'s one existing caller. |
| Fixed `compute_persistence_entropy` to guard against an empty diagram and an all-zero-lifetime diagram (both now return `0.0` by defined convention instead of `nan`/division-by-zero) | `src/mem/topology/metrics.py` | The identical-vectors synthetic test case (all pairwise distances zero) produces exactly this degenerate input; the old formula's `np.log(prob + 1e-6)` with `prob` potentially all-zero was fragile and undocumented. |
| Rewrote `TopologyStabilityGuard.verify_stability` to use a local `np.random.default_rng` (no longer mutates global numpy random state) and the new diagram-based API; added `verify_split_half_stability` | `src/mem/topology/stability.py` | Contract's VALIDATION section requires "bootstrap/split-half stability" — split-half did not previously exist at all. |
| New module: `PopulationSample` dataclass + `build_population_samples()` — groups per-cell embedding records (dict or `EmbeddingRecord`) into population samples by the first available of `slide_id`/`specimen_id`/`subject_id`/`patient_id`, with records lacking any such field kept as their own `REDUCED_ASSURANCE_NO_GROUP_METADATA` singleton group rather than dropped or silently merged | `src/mem/topology/population.py` (new) | Contract's INPUT/POPULATION DEFINITION sections, and directly closes the gap Stage 5 flagged ("patient/sample-level embedding aggregation does not exist anywhere yet"). `PopulationSample.embeddings` is always the full stacked array of per-cell vectors — never averaged — satisfying "a patient/sample is a SET of vectors... do not immediately average." |
| New module: `PopulationDescriptor` dataclass + `analyze_population_sample()`, `fit_scaler_pca()` (wired through the existing `FitGuard` so a non-train record ID raises `FitGuardError`), `compute_embedding_dispersion()`, `compute_knn_clustering_baseline()` | `src/mem/topology/population_analysis.py` (new) | Contract's required OUTPUTS (population descriptor table, source embedding hash, sample membership, parameters, runtime, warnings, exclusion reasons) and ANALYSIS section (fit-on-train-only scaling/PCA, kNN clustering/dispersion baselines reported alongside, not instead of, the TDA descriptor). |
| Updated the one direct `TopologyAnalyzer`/`compute_mcds` call site to the new `PersistenceResult`/`graph_modularity`-key API | `scripts/run_smoke_test.py` | This script's existing call (`births, deaths = tda.compute_persistence(...)`) would have raised `TypeError` against the new dataclass return regardless of whether the rename happened; fixed in the same pass since it is a trivial, directly-caused-by-this-stage's-own-change follow-on, same precedent as Stage 3/4's script touch-ups. |
| 31 new tests: synthetic validation battery (6: single cluster, separated clusters, circle, identical vectors, noisy versions, unequal sizes), mathematical safety (5), diversity-index naming/disclaimer (3), pipeline fail-closed behavior (3), population grouping as a set (4), population analysis/FitGuard wiring (4), bootstrap/split-half/cell-count/kNN-modularity stability analyses (4), kNN-clustering/dispersion baselines (2) | `tests/unit/test_stage6_topology.py` (new file) | Directly implements the contract's Stage 6 VALIDATION/TESTS/ACCEPTANCE requirements, with real synthetic-data experiments (not just unit assertions) for the bootstrap/cell-count/confounding analyses the contract asks to be actually run. |

**Verified correct via direct smoke scripts before writing tests (see section 3):** the circle fixture produces exactly one dominant, long-lived H1 interval; two well-separated Gaussian clusters produce exactly one dominant H0 interval (~150x longer than the next-longest); identical points produce zero finite H0 pairs and exactly one essential interval with zero entropy, with no crash.

**Not changed:** `src/mem/app/app.py`'s hardcoded `st.metric("MCDS Score", "0.642", "Stable")` (a real, separate fabrication — out of this stage's file scope, flagged for Stage 7's app-building TASK block, `KNOWN_ISSUES.md` #49); `scripts/run_research_results.py`'s topology call site (its `metrics.get('h0_entropy', ...)` access pattern still works unchanged against the new `metrics` dict, which kept the same key names plus additions — that script remains broken upstream from Stage 3/5's unrelated fixes, not newly broken here); `TopologyPipeline.__init__`'s unused `config_path` parameter (pre-existing, cosmetic, not a correctness bug); `anomaly/`, `knowledge_graph/`.

## 3. Commands actually executed (in order)

```
git log --oneline -5
git status --short                                                      # 56 files, Stage 1-5 unstaged changes
PYTHONPATH=src python -m pytest -q                                      # baseline: 463 passed, 2 skipped
find src/mem/topology -type f -name "*.py" | xargs wc -l
python -c "import gudhi"                                                 # ModuleNotFoundError (confirms never installed)
grep -rln "MCDS|mcds" --include="*.py" src/ tests/                      # app.py, topology/metrics.py, topology/pipeline.py
find tests -iname "*topology*" -o -iname "*diversity*" -o -iname "*mcds*"  # empty -- confirms zero existing tests
grep -rln "TopologyAnalyzer|topology.analyzer|TopologyPipeline" src/ tests/ scripts/
python -c "import sklearn, scipy, networkx"                             # all already present
pip install --quiet gudhi                                                # resolved 3.13.0
python -c "import gudhi; print(gudhi.__version__)"                       # 3.13.0
grep -n "gudhi|networkx" pyproject.toml requirements*.txt                # confirmed already declared
python -c "<gudhi RipsComplex + persistence() repro script>"            # confirmed (dim, (birth,death)) tuple shape -- confirms the old unpacking bug
# rewrote analyzer.py, metrics.py, stability.py, pipeline.py
PYTHONPATH=src python -c "<TopologyAnalyzer smoke: random cloud -- real H0/H1 diagrams, essential count>"
PYTHONPATH=src python -c "<circle fixture -- confirms exactly one dominant H1 loop>"
PYTHONPATH=src python -c "<population grouping + identical-vectors edge case smoke>"
PYTHONPATH=src python -c "<separated-clusters H0 smoke -- confirms dominant gap interval>"
PYTHONPATH=src python -m pytest -q                                      # 463 passed, 2 skipped (no regression after rewrite)
grep -rln "embeddings.schema|embeddings.storage" src/mem/topology       # (none yet -- confirms population.py needed to be written fresh)
# wrote population.py, population_analysis.py
# wrote tests/unit/test_stage6_topology.py
PYTHONPATH=src python -m pytest tests/unit/test_stage6_topology.py -q   # 31 passed on first run
PYTHONPATH=src python -m pytest -q                                      # final: 494 passed, 2 skipped, 0 failed, 0 collection errors
PYTHONPATH=src python -m mem.cli --help                                 # exit 0
PYTHONPATH=src python -c "import mem.topology.pipeline, mem.topology.population, mem.topology.population_analysis"  # import OK
grep -n "^import gudhi|^from gudhi" src/mem/topology/*.py               # empty -- confirms gudhi import stays lazy (inside compute_persistence only)
```

## 4. Test results

- **Final full suite: 494 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 5 baseline was 463/2/0/0.)
- **+31 new tests**, all passing, in `tests/unit/test_stage6_topology.py`.
- **2 skips unchanged**, both legitimate dependency-absent-path tests from Stage 5 (unrelated to topology).
- **No real dataset was acquired or read.** Every test uses `np.random.default_rng`-generated synthetic points or hand-constructed dict/`PopulationSample` fixtures — the "patients" `P1`/`P2` in the population-grouping tests are explicitly synthetic and flagged `is_synthetic=True`, never presented as real.
- **Not executed:** anything requiring real microscopy-derived embeddings; the contract's "REAL-DATA QUESTIONS" comparison (whether the descriptor adds information beyond simple baselines) — left explicitly open.

## 5. Evidence artifact locations

- `docs/stages/STAGE_6_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md`, `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 6 sections.
- `tests/unit/test_stage6_topology.py` — the new tests are the evidence; no separate run-manifest artifact was produced (topology analysis has no wired CLI entry point yet, same limitation as representation training in Stage 5).
- `git status --short` in the working tree shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **`mem.topology.population`/`population_analysis` are new, implemented, and unit-tested against synthetic fixtures, but not wired into any CLI command or into an actual `EmbeddingStorage.load_embeddings()` → population-grouping pipeline step.** They are called directly in tests against hand-constructed records, not against a real saved embedding run. Status: **IMPLEMENTED_UNVERIFIED** for the end-to-end wiring; **SYNTHETIC_VALIDATED** for the grouping/analysis logic itself.
2. **The contract's "REAL-DATA QUESTIONS" question is explicitly open**: whether the TDA/diversity-index descriptor adds information beyond simple cell-type-proportion, dispersion, or k-means-clustering baselines is unknown without real data. `compute_embedding_dispersion`/`compute_knn_clustering_baseline` exist as the comparison baselines this would require, not as an answer.
3. **No real-data morphological interpretation was performed or claimed.** Status: **REAL_DATA_VALIDATION_PENDING**.
4. **`src/mem/app/app.py`'s hardcoded `"MCDS Score": "0.642"` display was left untouched** — a real, separate fabrication, out of this stage's file scope, flagged for Stage 7.
5. **`compute_knn_graph_modularity`'s kNN-graph construction is O(n log n) via sklearn's `NearestNeighbors` but `TopologyAnalyzer.compute_persistence`'s underlying Rips-complex construction remains the inherent `gudhi` cost** — the `max_points` subsampling budget (default 2000) in `TopologyPipeline.analyze` bounds this, but was not stress-tested above a few hundred synthetic points in this stage's own tests (no real-scale data available to test against).
6. **`TopologyPipeline.__init__`'s `config_path` parameter remains unused** (stored but never read by any method) — pre-existing, cosmetic, not fixed this stage (not a correctness bug, out of the bounded-repair scope).
7. No project-scoped virtualenv was created; this stage ran against the same ambient Python 3.13.13 as Stages 0-5 (noted, not newly introduced).

## 7. Stage status

**Population-level morphology analysis (persistence computation, diversity-index components, kNN-graph modularity, population grouping-as-a-set, train-only PCA/scaler fitting, kNN-clustering/dispersion baselines, bootstrap/split-half stability): SYNTHETIC_VALIDATED.**
**Real-data morphological interpretation (including whether the descriptor adds information beyond simple baselines): REAL_DATA_VALIDATION_PENDING.**

No fabricated test results, metrics, or dataset statistics. Two real pre-existing defects were found and disclosed in full rather than quietly patched: the never-executed, genuinely broken `compute_persistence`, and the exception-swallowing fake-result fallback (plus two hardcoded mock metrics) in `TopologyPipeline.analyze`.

## 8. Next-stage prerequisites

For Stage 7 (rare-cell anomaly detection) to build on this cleanly:

1. `mem.topology.population.build_population_samples`/`PopulationSample` are stable and tested — Stage 7's mixture-design construction (which also needs genuine patient/group-level splits, per its own MIXTURE DESIGN section) can reuse this grouping logic rather than re-implementing patient/slide/field aggregation from scratch.
2. The real, working `TopologyAnalyzer`/`TopologyPipeline` are now available for Stage 7 or later reporting stages to actually call, if population-level topology descriptors are ever combined with anomaly-detection output (not required by Stage 7's own TASK block, but now possible).
3. `src/mem/app/app.py`'s hardcoded MCDS display (item 4 in section 6 above) is explicitly Stage 7's own scope to address when it builds the research-only application, not inherited as a pre-existing blocker from here — same pattern this stage just resolved for `preprocessing/stain` (Stage 3) and `detection/yolo.py` (Stage 4).
4. Wiring `population.py`/`population_analysis.py` into an actual CLI command (item 1 in section 6) is not a Stage 7 prerequisite, but should be done before anyone relies on population-level descriptors for real reporting.
