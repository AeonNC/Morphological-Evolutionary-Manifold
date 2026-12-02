# Layer 10 — Cohort-level biology-prior knowledge graph (first curated version)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting. Literature association is not causal evidence. No edge says an image, cell or patient carries a mutation.

## What was built
`configs/knowledge_graph/{nodes.csv,edges.csv}`: 15 nodes, 11 edges, validated by `build_biology_kg(..., strict=True)` (0 schema problems, 0 broken-evidence edges) and by `tests/unit/test_curated_kg.py` (3 tests).

Three layers, kept separate by node id prefix and evidence type:
1. **Literature (cohort-level prior)**, 6 edges, all `association_type=direct`:
   - WHO-HAEM5 entity → defining alteration, for APL/PML::RARA, AML/NPM1, AML/CBFB::MYH11 and AML/RUNX1::RUNX1T1. Source: Khoury et al., *Leukemia* 2022;36:1703–1719, doi:10.1038/s41375-022-01613-1, **Table 7** (checked via PMC9252913, 2026-11-14).
   - Hairy cell leukaemia → BRAF V600E (47/47 patients evaluated) and → hairy-projection morphology. Source: Tiacci et al., *NEJM* 2011;364:2305–15, doi:10.1056/NEJMoa1014209 (checked via PubMed 21663470 / PMC3689585).
2. **Dataset**, 3 edges: MLL23 (Zenodo 10.5281/zenodo.14277609 v1) includes the labels `hairy_cell`, `promyelocyte_atypical` and `myeloblast`, with val counts from lock `461df949`.
3. **Hypotheses**, 2 edges, `association_type=inferred`, citation `UNKNOWN`:
   - The MLL23 `hairy_cell` label matches the literature's hairy-projection morphology.
   - The `promyelocyte_atypical` label corresponds to APL-type cells.

   Neither is stated by any source checked in this session. Both must be checked against the MLL23 dataset paper's label definitions.

All 11 edges are `ai_proposed` (no human review yet; the schema rejects AI identities as reviewers). No edge is patient-linked. No dataset label points at a fusion or mutation node (enforced by the test).

## Image-derived observations
MEM's per-class results (Layer 05/06 `val_metrics.json`; Layer 09 `rare_cell_benchmark.json`) stay in their own artefacts and are **not** graph edges. They are about cell-type labels in MLL23, never about genetics.

## Limitations and next steps
- Small, hand-curated graph; WHO ICC 2022 differences are noted only in edge uncertainty text.
- MLL-Helmholtz, the dataset with patient-level genetic-entity labels, is BLOCKED (incomplete download). When available, it would support **cohort-summary** edges (entity → morphology distribution), still not per-image genetics.
- Needed: human review of each edge by the team or guide, recorded as a real `human_review` entry.
