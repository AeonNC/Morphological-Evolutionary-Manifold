# Layer 08 — Population structure / topology: pre-registered plan

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Written 2026-11-14, **before** any Layer 08 result was seen.

## Population unit
MLL23 has no patient, specimen or slide identifiers, so no real population exists. The unit is a **synthetic bag**: val-partition cells sampled to a known cell-type composition. Bags are not patients, specimens or clones (`is_synthetic=True`, `assurance=SYNTHETIC_BAG` on every record). Persistent homology here is evaluated as a *diversity descriptor of a cell set*, nothing more.

## Inputs
Dumped outputs (`scripts/dump_val_logits.py`) of a finished Layer 05/06 run: train embeddings (to fit StandardScaler + PCA-20 only) and val embeddings/logits/labels (the cell pool). Primary: `mll23_efficientnet_b0_s42` (best Layer 05 val balanced accuracy at the time of writing); repeated on `mll23_resnet50_s42` for cross-model consistency.

## Design
Full factorial: types per bag k ∈ {1, 2, 4, 8} × Dirichlet evenness α ∈ {0.3, 3.0} × bag size n ∈ {100, 300} × 10 replicates = 160 bags, seed 42. Only classes with ≥ 100 val cells are eligible. No within-bag reuse; cells may recur across bags.

## Descriptors
- Ground truth: Shannon entropy and richness of true types.
- B1 "classify then count": entropy of predicted labels.
- B2: dispersion (mean distance to centroid in PCA space).
- T: H0/H1 persistence entropy, total H0 persistence, kNN-graph modularity (Vietoris–Rips, gudhi).

## Questions (reported as numbers; no outcome assumed)
1. Spearman ρ with true entropy, bootstrap 95 % CI over bags.
2. 5-fold CV R² for true entropy: B1, B1+B2, B1+B2+T, T alone. **Topology "adds information" only if B1+B2+T beats B1+B2.**
3. Split-half reliability: ρ between descriptors on two disjoint random halves of each bag.
4. Bag-size confound: ρ of each descriptor with n among bags of equal k.

## Known limitations (stated in advance)
- Bags share cells → CIs over bags are optimistic.
- Image-level split, single source → no source/stain confound test possible on MLL23; needs a second dataset (C-NMC pending, MLL-Helmholtz blocked).
- Embeddings come from a classifier trained on cell-type labels, so they are built to separate types; B1 is therefore a strong baseline by construction.
- MCDS (`compute_mcds`) stays exploratory: no validation target exists for its weights.

## Amendment 1 (2026-11-14 09:22 UTC, before any Layer 08 result existed)
The first launch failed closed: with `min_pool = 100` a single-type bag of 300 cells drew `smudge_cell` (149 val cells). Rule changed to `min_pool >= largest bag size`, now enforced in code; `min_pool = 300`.
Consequences, stated now: eligible types are the 8 val classes with >= 300 cells (myeloblast 1291, neutrophil_segmented 1076, lymphocyte 830, hairy_cell 490, monocyte 377, eosinophil 368, normoblast 311, promyelocyte_atypical 305). Every k = 8 bag therefore contains the same 8 types (only proportions vary). The hard maturation classes (myelocyte, metamyelocyte, band) are excluded, which makes baseline B1 ("classify then count") easier and raises the bar for topology.
