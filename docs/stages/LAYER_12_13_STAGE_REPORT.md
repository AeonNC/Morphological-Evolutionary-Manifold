# Stage report — Layer 12 (review interface, contract alignment) and Layer 13 (patient-level validation, in progress)

Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Date: 2026-11-17/18 (IST). Branch `phase1-2-rebuild`, head `8f27106` at writing.

## A. Stage and scope
- **Authorized:** make the research interface show MEM's full output (cell level, population level, rare-cell, biological context) with evidence, aligned to the "Output expectations" contract; validate case-level output at patient level (Layer 13, pre-registered 2026-11-17 19:00 UTC).
- **Intentionally excluded:** any leukaemia diagnosis, MRD result or patient genetics; multi-field sample grouping in the UI (not built yet); stain-normalization ablation; whole-smear evaluation (no labelled smears).

## B. Implementation summary
| File | Change and reason |
|---|---|
| `src/mem/app/explain.py` (new) | Per-cell evidence: validation track record, plain-language explanation (no certainty wording), morphology checklist (AI-drafted, pending sign-off), HTML research report. |
| `src/mem/app/case_analysis.py` (new) | Case-level output: candidate-abnormal-cell review flag with Wilson CIs and miss probabilities; MTDI components (entropy, embedding dispersion, optional persistence entropy); rare-cell scores with a validation-selected threshold, flagged count and ranked gallery; Layer 10 biological context; embedding map. |
| `src/mem/app/review_app.py` | Wires all of the above into the Streamlit interface; reviewer sees the model's exact crop; HTML + JSON export. |
| `src/mem/app/review_assistant.py` | Exposes per-cell embeddings of the last analysis (for population metrics and the map). |
| `scripts/build_track_record.py` (new) | Track record and rare-cell reference from **validation** outputs only, hash-tied to the checkpoint. |
| `scripts/smoke_review_assistant.py` | `--val-sample` (one val image per class, never test); writes explanations, case analysis and HTML. |
| `scripts/run_patient_level_aml.py`, `build_cnmc_patient_lock.py`, `cnmc_patient_eval.py`, `queue_layer13.sh` (new) | Layer 13 per the pre-registered protocol. |
| `configs/app/review_assistant.yaml` | Track-record and rare-cell reference paths. |
| `tests/unit/test_explain.py`, `test_case_analysis.py` (new) | Mathematics, contracts and wording guards. |

## C. Execution evidence (commands actually run)
- Local: `PYTHONPATH=src pytest tests/unit/test_case_analysis.py tests/unit/test_explain.py tests/unit/test_review_assistant.py` → **41 passed** (commit 8f27106).
- Colab T4: `scripts/build_track_record.py ... --rare-cell-out ...` → track record for 18 classes; val kNN-5 similarity percentiles 1/5/50 = 0.889 / 0.941 / 0.986.
- Colab T4: `scripts/smoke_review_assistant.py --val-sample 18` (commit b443768) and on 4 named val images (commit 0c83b66): all ran; every wrong or near-tied suggestion was routed to review; candidate-abnormal flag raised for blast / atypical promyelocyte / hairy-cell images and not for a segmented neutrophil.
- Colab T4: `scripts/queue_layer13.sh` launched 2026-11-17 19:07 UTC; unpack done; 13A started 19:10 UTC. **No Layer 13 result exists yet.**
- Full suite on Colab was last run at commit 8a73219 (713 passed, 4 skipped); it has **not** been re-run on the code added since.

## D. Acceptance matrix (contract §3–§7, interface scope)
| Requirement | Implemented | Executed | Evidence | Limitation |
|---|---|---|---|---|
| A. Data audit display | Partly (reports, not in UI) | Yes (offline) | `docs/stages/LAYER_02_MLL23_REPORT.md`, locks | Not shown in the interface |
| B. Boxes with model scores, crops, detector provenance | Yes | Yes | smoke outputs | No per-crop quality flags yet |
| C. One embedding per cell, row→record map, exploratory map | Partly | Yes | `last_embeddings`, embedding map | Per-run embedding array + index not saved as artifacts |
| C. Predictions only for the trained task | Yes | Yes | 18 MLL23 classes | — |
| D. Composition, dispersion, topology, MTDI naming | Yes (single field) | Yes | case analysis | No genuine sample grouping in the UI; stability diagnostics not shown |
| E. Per-cell scores, ranked gallery, val-selected threshold + provenance, flagged count | Yes | Unit-tested; Colab run pending for the gallery | `rare_cell_summary` | Single-field aggregation only; no bag alert rule |
| F. Curated context, direct vs inferred, review status | Yes | Yes | Layer 10 KG | Edges are `ai_proposed` |
| Wording: no leukaemia / MRD conclusions | Yes | Unit-tested | `test_contract_wording_and_rare_cell_threshold` | — |
| §4 Saved run artifacts (config, env, inventory, integrity check) | No (JSON + HTML export only) | — | — | To do |
| §6 Fail-closed on mismatched checkpoint / references | Yes | Unit-tested | track-record and reference hash checks | — |
| §7 CPU synthetic end-to-end test of the interface path | No | — | — | To do |
| Layer 13A AML vs control (patient level) | Yes | Running | `/content/l13.log` | One AML subtype; same laboratory as MLL23 |
| Layer 13B ALL vs normal (C-NMC, patient-disjoint) | Yes | Queued | — | Likely cut by the GPU quota |

## E. Test summary
41 passed, 0 failed, 0 skipped locally (3 interface test files). Not executed: full suite on Colab for commits after 8a73219; Streamlit UI in a browser (no interactive run this stage).

## F. Artifacts
- Committed source: files in section B; `docs/DECISIONS.md` (Layer 13 pre-registration).
- Runtime outputs (Drive, not in git): `runs/layer12/track_record_mll23_efficientnet_b0_s42.json`, `runs/layer12/rare_cell_reference_mll23_efficientnet_b0_s42.json`, `MEM/demo/MEM_review_report_demo.html`, `MEM/demo/MEM_case_report_demo.html`; Layer 13 outputs will appear in `runs/layer13_aml/`, `runs/layer13_cnmc/`.

## G. Remaining risks
- The candidate-abnormal review flag is not yet validated at patient level (Layer 13 pending).
- Single-cell MLL23 images stand in for smear fields; whole-smear performance is unknown.
- The morphology checklist and knowledge-graph edges are AI-drafted and await expert sign-off.
- MLL-Helmholtz shares a laboratory with MLL23: the overlap audit must pass before any claim.
- Colab free GPU quota: Layer 13B training may not finish this session.

## H. Status
| Capability | Status |
|---|---|
| Per-cell explanations (track record, wording, checklist) | REAL_DATA_VALIDATED (wiring on real val images); checklist content unreviewed |
| Case-level review flag | IMPLEMENTED_UNVERIFIED at patient level (Layer 13 running) |
| MTDI components in the interface | SYNTHETIC_VALIDATED (unit tests) + real single-field runs |
| Rare-cell threshold, gallery, flagged count | SYNTHETIC_VALIDATED |
| Biological context display | REAL_DATA_VALIDATED (reads the real Layer 10 graph) |
| Saved run artifacts per contract §4 | NOT_STARTED |
| Layer 13A / 13B | IMPLEMENTED_UNVERIFIED (13A executing; 13B queued) |

## I. Next action
Finish Layer 13A (and 13B when GPU allows), report patient-level metrics against the pre-registered protocol, then replace the flag's "not validated" status with the measured numbers. Next bounded interface task: per-run saved artifacts (§4) and a CPU synthetic end-to-end test (§7). Prerequisites: GPU quota for 13B; no new data needed for the interface tasks.
