# Stage report — Layer 12 (review interface, contract alignment) and Layer 13 (patient-level validation)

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
- Colab T4: `scripts/queue_layer13.sh` launched 2026-11-17 19:07 UTC; 13B finished 19:25 UTC, 13A 19:31 UTC. Results: `docs/evidence/layer13_results.md`. CPU follow-ups (2026-11-18): `scripts/layer13_posthoc.py` → `docs/evidence/layer13/layer13_posthoc.json`.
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
| Layer 13A AML vs control (patient level) | Yes | Done: AUROC 1.00 (92 patients); any-cell rule specificity 0.12 (refuted) | `docs/evidence/layer13/layer13_aml_patient_level.json` | One AML subtype; same laboratory as MLL23; licence UNKNOWN |
| Layer 13B ALL vs normal (C-NMC, patient-disjoint) | Yes | Done: patient AUROC 0.954 [0.866, 1.00]; specificity 6/14 at 0.5 | `docs/evidence/layer13/cnmc_*.json` | Pre-segmented cells; biased towards ALL; val too small to calibrate |

## E. Test summary
41 passed, 0 failed, 0 skipped locally (3 interface test files). Not executed: full suite on Colab for commits after 8a73219; Streamlit UI in a browser (no interactive run this stage).

## F. Artifacts
- Committed source: files in section B; `docs/DECISIONS.md` (Layer 13 pre-registration).
- Runtime outputs (Drive, not in git): `runs/layer12/track_record_mll23_efficientnet_b0_s42.json`, `runs/layer12/rare_cell_reference_mll23_efficientnet_b0_s42.json`, `MEM/demo/MEM_review_report_demo.html`, `MEM/demo/MEM_case_report_demo.html`; Layer 13 outputs will appear in `runs/layer13_aml/`, `runs/layer13_cnmc/`.

## G. Remaining risks
- The case flag now uses the suspicious-cell fraction (≥ 10.4 % of ≥ 25 cells). Its threshold was derived on 13A, so it still needs an independent cohort (other subtypes, MDS/reactive controls, another laboratory).
- Governance gap: MLL-Helmholtz and C-NMC were used before their licences were recorded (DECISIONS 2026-11-18 16:20 UTC); MLL-Helmholtz licence still UNKNOWN.
- Single-cell MLL23 images stand in for smear fields; whole-smear performance is unknown.
- The morphology checklist and knowledge-graph edges are AI-drafted and await expert sign-off.
- MLL-Helmholtz shares a laboratory with MLL23: the overlap audit must pass before any claim.

## H. Status
| Capability | Status |
|---|---|
| Per-cell explanations (track record, wording, checklist) | REAL_DATA_VALIDATED (wiring on real val images); checklist content unreviewed |
| Case-level review flag | Any-cell rule REFUTED at patient level; fraction rule IMPLEMENTED (unit-tested), threshold from 13A, needs independent validation |
| MTDI components in the interface | SYNTHETIC_VALIDATED (unit tests) + real single-field runs |
| Rare-cell threshold, gallery, flagged count | SYNTHETIC_VALIDATED |
| Biological context display | REAL_DATA_VALIDATED (reads the real Layer 10 graph) |
| Saved run artifacts per contract §4 | NOT_STARTED |
| Layer 13A / 13B | VERIFIED_COMPLETE against the pre-registered protocol (results in `docs/evidence/layer13_results.md`) |

## I. Next action
Layer 13 is reported. Next bounded tasks: contract §4 per-run artifacts and §7 CPU synthetic end-to-end test; full test suite on Colab (needs torch/gudhi); record the MLL-Helmholtz licence (person); find an independent cohort with hard negatives to validate the case flag.
