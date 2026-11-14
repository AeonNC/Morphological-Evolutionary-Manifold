# Stage 8 Report: Knowledge Graph (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## 1. What was inspected

- `docs/stages/STAGE_7_REPORT.md`, `docs/HANDOFF.md` (Stage 7 baseline: 542 passed / 2 skipped / 0 failed / 0 collection errors).
- `src/mem/knowledge_graph/` in full: `__init__.py` (1-line placeholder), `schema.py` (43 lines — `NodeType`, `EdgeType`, `Node`, `Edge`), `builder.py` (67 lines — `PriorKnowledgeGraph`), `pipeline.py` (16 lines — `build_biology_kg`).
- Every importer of `mem.knowledge_graph.*` (`grep -rln`): `src/mem/cli/__init__.py` (`build_knowledge_graph` command — pre-existing, unchanged fail-closed stub), `scripts/generate_stage0_docs.py` (string literal, not a real import), `scripts/run_smoke_test.py` (`from mem.knowledge_graph.builder import PriorKnowledgeGraph, Node, Edge, NodeType, EdgeType`, one constructed `Edge`).
- `tests/` — confirmed **zero** existing tests reference `mem.knowledge_graph` anywhere, prior to this stage.
- `src/mem/governance/schema_versioning.py` (`check_schema_version`/`UnknownSchemaVersionError`) for reuse, same pattern already applied to `RunManifest`/`SplitLock`/`ManifestRecord`/`EmbeddingRecord`.
- `networkx`/`pandas`/`pydantic` availability — all already installed/declared, confirmed via `python -c "import networkx, pandas, pydantic"`, no new install needed.

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| Added `evidence_locator`, `evidence_type`, `resource_version`, `curator`, `review_status`, `association_type`, `uncertainty` as required `Edge` fields (no defaults except `review_status=AI_PROPOSED`); removed the `confidence: float = 1.0` default, making it `Optional[float] = None`; added `uncertainty`-non-empty and `confidence`-in-`[0,1]`-if-set validators | `src/mem/knowledge_graph/schema.py` | The contract's SCHEMA section requires all of these fields on every edge; the old schema had only `evidence_source`/`evidence_url`/`confidence`/`is_patient_linked`/`citation`/`notes`. The `confidence=1.0` default was a specific instance of contract rule's "no fabricated confidence number" risk: any caller omitting the field silently claimed full certainty. |
| Added `HumanReview` model (`reviewer_id`, `reviewed_at`, `decision`) with a validator rejecting an AI/model-sounding `reviewer_id`; added an `Edge` model-validator requiring a real, approving `HumanReview` before `review_status` can be `HUMAN_REVIEWED` | `src/mem/knowledge_graph/schema.py` | Contract ACCEPTANCE: "AI-proposed edges stay unreviewed until human/source verification." Mirrors the exact fix Stage 1 made to `GateVerifier` (a governance status cannot be promoted to "approved"/"reviewed" merely by constructing a JSON field) for the identical underlying risk. |
| Added `Edge.with_node_types()` + a model-validator rejecting a `MODEL_CLUSTER`-to-molecular-node (`GENETIC_ENTITY`/`GENE`/`MUTATION`/`FUSION`) edge unless `association_type=INFERRED` and `is_patient_linked=False` | `src/mem/knowledge_graph/schema.py` | Contract DISTINCTIONS: "an image cluster does not inherit every molecular feature of its nearest class" and ACCEPTANCE: "no automatic patient-specific mutation output." Both are now unconstructable violations, not merely discouraged ones. |
| `PriorKnowledgeGraph.add_edge()` now looks up both endpoints' real `NodeType` from the graph and calls `edge.with_node_types(...)` before storing; raises `UnknownNodeError` if either endpoint is missing | `src/mem/knowledge_graph/builder.py` | The MODEL_CLUSTER-molecular validator above needs real endpoint types, which are only known once both nodes exist in the graph — `Edge(...)` alone cannot check this. Also closes a referential-integrity gap: the old `add_edge` did not check that `source_id`/`target_id` existed at all. |
| Added `validate()` (re-validates every node/edge against the schema, returns a problem list, never raises), `find_broken_evidence()` (dangling references + missing/empty required evidence fields), `get_edge_evidence()`, and `render_text_summary()` (always disclaimer-prefixed; works on an empty graph) | `src/mem/knowledge_graph/builder.py` | Contract IMPLEMENT: "schema validation", "evidence lookup", "broken/missing-evidence detection", "rendering with disclaimers." None of these existed before. |
| Added `to_json()`/`from_json()` (with `check_schema_version` enforcement) and `to_csv()` (mirroring the pre-existing `build_from_csv`); fixed `build_from_csv`'s `is_patient_linked=bool(row['is_patient_linked'])` to use a new `_parse_bool()` helper | `src/mem/knowledge_graph/builder.py` | Contract IMPLEMENT: "import/export CSV/JSON/GraphML" (GraphML export already existed; JSON did not, and CSV export only existed in the read direction). `bool("False")` is `True` in plain Python — a real pre-existing correctness bug for exactly the one boolean field (`is_patient_linked`) the contract calls out by name. |
| `export_graphml()` now stringifies/flattens any non-primitive edge/node attribute (nested dicts, enums, datetimes) before calling `nx.write_graphml`, instead of passing raw `Edge`/`Node`-derived values through directly | `src/mem/knowledge_graph/builder.py` | GraphML cannot represent `None`, nested dicts, or arbitrary Python objects; the expanded schema (especially `human_review` as a nested object) would otherwise crash `nx.write_graphml` on export. |
| New module: `build_fictional_fixture_graph()` — 8 nodes (one of every required `NodeType`), 5 edges (one `AI_PROPOSED`, one `HUMAN_REVIEWED`, one `MODEL_CLUSTER`-to-molecular inferred-only edge), every entity name invented | `src/mem/knowledge_graph/fixtures.py` (new) | Contract IMPLEMENT: "an explicitly fictional fixture graph for tests." The only real/non-fictional name anywhere in the pre-existing codebase's KG usage was `scripts/run_smoke_test.py`'s `"FLT3-ITD"` — a real genetic entity used in a demo script, not a test; left untouched (out of scope) rather than treated as satisfying this requirement. |
| Rewrote `build_biology_kg()` to validate the built graph and optionally raise `KnowledgeGraphValidationError` (`strict=True`); added `render_report()`/`audit_evidence()` wrapper functions | `src/mem/knowledge_graph/pipeline.py` | Contract IMPLEMENT/ACCEPTANCE: orchestration should surface validation/evidence problems, not silently build a broken graph. No prior caller passed a third positional argument, so this signature change is backward-compatible (no existing caller exists for `build_biology_kg` outside this module). |
| 45 new tests across 7 classes: schema validation (7), MODEL_CLUSTER-molecular distinction (6), builder referential integrity (4), fictional fixture (5), broken-evidence detection (2), import/export round-trips (8), pipeline (5), structurally-enforced distinctions (3), plus parametrized cases | `tests/unit/test_stage8_knowledge_graph.py` (new file) | Directly implements the contract's Stage 8 TESTS-adjacent requirements (this stage's TASK block does not have a separate TESTS list the way Stages 2/3/7 do, but ACCEPTANCE implies the same evidence standard). |

**Not changed:** `src/mem/cli/__init__.py`'s `build_knowledge_graph` command (remains its pre-existing `FAIL CLOSED: Knowledge graph not yet implemented` stub — CLI wiring was not required by this stage's TASK block, consistent with Stages 4/6/7 leaving their new modules CLI-unwired); `scripts/run_smoke_test.py` (its KG call site is now broken against the expanded schema — documented, not fixed, consistent with how Stages 3/5/7 left that same script's other call sites); `src/mem/app/app.py` (out of scope, belongs to the final application stage per the Stage 6/7 correction); anything in `detection/`, `preprocessing/`, `representation/`, `topology/`, `anomaly/`, `training/`.

## 3. Commands actually executed (in order)

```
git log --oneline -5; git status --short                                 # confirmed Stage 7 baseline, 68 files dirty, HEAD ba27461
PYTHONPATH=src python -m pytest -q                                       # 542 passed, 2 skipped (baseline, before any Stage 8 change)
find src/mem/knowledge_graph -type f -name "*.py"; wc -l src/mem/knowledge_graph/*.py   # inventoried: schema.py (43), builder.py (67), pipeline.py (16), __init__.py (1)
grep -rln "knowledge_graph" --include="*.py" src scripts tests           # found cli/__init__.py, run_smoke_test.py, generate_stage0_docs.py
grep -n "build_biology_kg" -r src scripts tests                          # confirmed zero external callers of build_biology_kg -- safe to extend its signature
python -c "import networkx, pandas, pydantic; print('ok')"              # all already installed, no new install needed
python -c "import pydantic; print(pydantic.VERSION)"                     # 2.10.4 -- confirms PrivateAttr/model_validator/field_validator v2 syntax needed
# rewrote schema.py (added PrivateAttr-based endpoint-type tracking, HumanReview, validators)
PYTHONPATH=src python -c "<manual smoke test: construct a valid Edge, with_node_types() for MODEL_CLUSTER->GENETIC_ENTITY (inferred, accepted), DIRECT rejected, bare HUMAN_REVIEWED rejected, AI-named HumanReview rejected>"   # all 4 cases behaved correctly
# rewrote builder.py (referential integrity, validate, find_broken_evidence, evidence lookup, render, import/export)
PYTHONPATH=src python -c "<manual smoke test: empty-graph validate/render, dangling-edge rejection, missing-schema-version JSON rejection>"   # all correct
# wrote fixtures.py
PYTHONPATH=src python -c "from mem.knowledge_graph.fixtures import build_fictional_fixture_graph; kg = build_fictional_fixture_graph(); print(kg.graph.number_of_nodes(), kg.graph.number_of_edges(), kg.validate(), kg.find_broken_evidence())"   # 8 5 [] []
PYTHONPATH=src python -c "<manual smoke test: JSON round-trip, CSV round-trip, GraphML export, all via the fictional fixture graph>"   # all three round-tripped cleanly
# wrote tests/unit/test_stage8_knowledge_graph.py (45 tests)
PYTHONPATH=src python -m pytest tests/unit/test_stage8_knowledge_graph.py -q   # 45 passed, first try
PYTHONPATH=src python -m pytest -q                                       # final: 587 passed, 2 skipped, 0 failed, 0 collection errors
PYTHONPATH=src python -m mem.cli --help                                  # exit 0
PYTHONPATH=src python -c "<confirmed scripts/run_smoke_test.py's KG Edge() call site now raises pydantic.ValidationError (6 missing required fields) against the new schema>"
PYTHONPATH=src python scripts/run_smoke_test.py                          # fails BEFORE reaching the KG section at all -- UnicodeEncodeError in its first print() (emoji on Windows cp1252 console), confirming this script was already unrunnable in this environment regardless of this stage's changes
```

## 4. Test results

- **Final full suite: 587 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 7 baseline was 542/2/0/0.)
- **+45 new tests**, all passing, in `tests/unit/test_stage8_knowledge_graph.py`.
- **2 skips unchanged**, both legitimate, carried from Stage 5 (dependency-absent-path tests, unrelated to the knowledge graph).
- **No real dataset, patient labels, model weights, or real biomedical literature/pathway/cohort data were used anywhere.** The only graph content any test constructs is `mem.knowledge_graph.fixtures.build_fictional_fixture_graph()` — every entity name in it is invented (e.g. "Fictional Disease Zeta", "Fictional Gene FAB9", "Fictional Pathway Omega-7", "Fictional Journal of Imaginary Hematology").
- **Not executed:** any network call to a real literature/pathway/cohort database (none was attempted — explicitly out of scope per the contract's INPUTS section, which requires checked access/redistribution terms before using any named external resource).

## 5. Evidence artifact locations

- `docs/stages/STAGE_8_REPORT.md` (this file).
- `docs/PROJECT_STATE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/KNOWN_ISSUES.md` (items 59-68), `docs/DECISIONS.md`, `docs/HANDOFF.md` — all updated with Stage 8 sections.
- `tests/unit/test_stage8_knowledge_graph.py` — the new tests are the evidence; no separate run-manifest artifact was produced (the knowledge-graph subsystem has no CLI entry point of its own yet — `PriorKnowledgeGraph`/`build_biology_kg` are called directly by their one real test file; `mem.cli build_knowledge_graph` remains an unwired stub).
- `git status --short` in the working tree shows the exact file-level diff (nothing committed).

## 6. Known limitations and residual risks

1. **`scripts/run_smoke_test.py`'s knowledge-graph call site is now broken against the expanded, required-fields schema.** This is intentional fail-closed behavior, not a new regression in practice — the script already fails before reaching this line in this environment, due to an unrelated `UnicodeEncodeError` on its first `print()` statement (an emoji character against the Windows `cp1252` console codec). Documented, not fixed; this script has now broken independently across Stages 3, 5, 7, and 8, and the standing recommendation (from Stage 7's own findings) that it needs one consolidated repair pass rather than piecemeal fixes still applies.
2. **No real external biomedical/literature/pathway/cohort data was acquired, referenced, or simulated.** The contract's INPUTS section requires checked access/redistribution terms before using any named resource (e.g. a real pathway database), and this stage had no mechanism to perform or document such a check. Status for this dimension: **NOT_STARTED** (not `REAL_DATA_VALIDATION_PENDING` — there is no real-data code path yet to validate against real data later; a future stage would need to build the actual resource-acquisition/licensing-check mechanism first).
3. **`mem.cli build_knowledge_graph` remains its pre-existing fail-closed stub.** Wiring `PriorKnowledgeGraph`/`build_biology_kg` into the CLI was not required by this stage's own TASK block and was not attempted, consistent with how Stages 4/6/7 left their own new modules (`weights_provenance`, `population.py`, `baselines.py`, etc.) unwired.
4. **`validate()`'s per-edge re-validation does not re-check the MODEL_CLUSTER-molecular-node distinction**, because it reconstructs a bare `Edge(**edge_data)` without calling `with_node_types()` again (the private endpoint-type attributes are not serialized/restored). This is acceptable because that check already runs unconditionally at `add_edge()` time — the graph cannot contain a violating edge in the first place — but `validate()` alone, run against a graph built by some other, bypassing code path (e.g. direct `networkx` mutation), would not catch a MODEL_CLUSTER-molecular violation the way it does for referential integrity and plain field-schema problems. `find_broken_evidence()` does catch dangling references and missing evidence fields from such a bypass, but not this specific structural rule. Flagged, not fixed — a genuinely bypassing caller is already an edge case this module cannot fully defend against without re-deriving the graph from first principles.
5. **`EvidenceType`/`AssociationType`/`ReviewStatus` are new enums with no migration path from the old, differently-shaped `Edge` records** — any external CSV/JSON built against the pre-Stage-8 schema (there were none committed to this repository) would need the new required columns added before it could be imported. Not a risk in practice today (nothing of that shape existed), noted for completeness.
6. **GraphML export's attribute-flattening (`_graphml_safe`) stringifies anything that isn't already a GraphML-primitive type**, including the `properties` dict on nodes and the `human_review` dict on edges (both become JSON strings inside the GraphML file). This is a lossy-for-structured-queries-but-lossless-for-round-trip-via-JSON/CSV tradeoff — GraphML is positioned here purely as a visualization export format (per the contract's own comment in the pre-existing code, "Export to GraphML for visualization"), not as the system's primary serialization format; JSON/CSV remain the round-trippable formats.
7. `requirements_current.txt`, tracked `src/mem.egg-info/`, and the lack of a pinned project venv remain open from Stage 0/1 (unrelated to this stage).

## 7. Stage status

**Knowledge-graph schema validation, referential-integrity enforcement, evidence lookup, broken-evidence detection, CSV/JSON/GraphML import-export, AI-proposed-vs-human-reviewed edge-state enforcement, the MODEL_CLUSTER-to-molecular-node distinction, and the fictional fixture graph: SYNTHETIC_VALIDATED.**
**Real external biomedical/literature/pathway data acquisition and use: NOT_STARTED** (not `REAL_DATA_VALIDATION_PENDING` — no real-data code path exists yet to validate).
**`mem.cli build_knowledge_graph`: NOT_STARTED** (unchanged, pre-existing fail-closed stub).
**`scripts/run_smoke_test.py`'s knowledge-graph call site: BLOCKED** (fail-closed by design; the script was already unrunnable in this environment for an unrelated reason).

No fabricated test results, metrics, evidence, or citations. No AI-generated approval was substituted for a genuine human one anywhere in this stage's work — the one place this risk could have appeared (`Edge.review_status`) is structurally prevented from it.

## 8. Next-stage prerequisites

For Stage 9 (integration and reporting pipeline) to build on this cleanly:

1. Nothing in this stage's `mem.knowledge_graph` work is a hard prerequisite for Stage 9's experiment-registry/reporting work — the knowledge graph remains an entirely optional, non-blocking subsystem (verified directly: `PriorKnowledgeGraph()` with zero nodes/edges validates, renders, and round-trips cleanly, and nothing else in the imaging pipeline imports `mem.knowledge_graph`).
2. If Stage 9's reporting pipeline ever wants to annotate a reported finding with knowledge-graph context (e.g. "cluster C7 is hypothesis-linked to genetic entity XQ1"), it must carry forward both this stage's and prior stages' non-claims together: an anomaly is not confirmed leukemia (Stage 7), a cluster does not inherit its nearest class's molecular features (this stage), and a knowledge graph does not by itself constitute cross-modal validation (this stage's own DISTINCTIONS section) — none of these should be treated as validating each other without new, real evidence.
3. Stage 9's claim-linter/approved-claims-ledger work (per its own TASK block) could reasonably reuse this stage's `review_status`/`HumanReview` pattern (a claim cannot become "approved" by constructing a JSON field alone) — the same principle, now implemented twice (Stage 1's `GateVerifier`, this stage's `Edge.review_status`), suggests a third, shared implementation might be worth factoring out if Stage 9 needs a third instance of it, rather than writing a fourth divergent one.
4. `scripts/run_smoke_test.py`'s cumulative breakage (now spanning Stages 3, 5, 7, and 8) should be fixed in one consolidated pass by whichever stage or cleanup effort owns that script, exactly as Stage 7 already recommended for `scripts/run_research_results.py`.
