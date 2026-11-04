# MEM Claim Scope

## Research Use Only

> **Research Use Only.** MEM is a computational research framework and is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or minimal/measurable residual disease reporting.

## Permitted Claims

| Claim | Scope | Required Qualifier |
|-------|-------|-------------------|
| Blood-cell detection | Full-field localization | Research only |
| Morphology embeddings | Representation learning | Research only |
| AML/ALL classification | Morphology-associated | Research only |
| Morphological subpopulations | Computational descriptors | Not genomic clones |
| MCDS | Exploratory proxy | *Not molecularly validated* |
| Rare-cell detection | Simulated | *Not clinical MRD* |
| Biological priors | Cohort-level | *Not patient-specific* |

## Prohibited Claims

| Prohibited Term | Reason |
|-----------------|--------|
| MRD-positive / MRD-negative | Clinical MRD claim without registered reference data |
| Clinical MRD result | Clinical MRD claim without registered reference data |
| Clinical MRD sensitivity | Clinical MRD claim without registered reference data |
| MRD assay | Clinical MRD claim without registered reference data |
| Genomic clone | Genomic clone claim without paired molecular validation |
| Clone count | Clone count claim without paired molecular validation |
| Phylogeny | Phylogeny claim without paired molecular validation |
| Clonal lineage | Clonal lineage claim without paired molecular validation |
| Clonal evolution reconstruction | Clonal evolution reconstruction claim without paired molecular validation |
| Mutation detected | Mutation claim without registered molecular ground truth |
| Diagnosis of leukemia | Diagnosis claim without clinical validation |

## Conditional Claims

These terms are prohibited **unless** paired with the required qualifier:

| Term | Required Qualifier |
|------|-------------------|
| MRD | "simulated" or "rare-cell" or "rare leukemia-like" or "controlled low-prevalence" |
| Minimal residual disease | "simulated" or "rare-cell" or "rare leukemia-like" or "controlled low-prevalence" |
| Measurable residual disease | "simulated" or "rare-cell" or "rare leukemia-like" or "controlled low-prevalence" |
| Clone | "morphology-derived" or "computational" or "embedding-derived" |
| Clonal | "morphology-derived" or "computational" or "embedding-derived" |
| Mutation | "cohort-level" or "public" or "literature" or "TCGA" or "GEO" or "cBioPortal" |
| Genomic | "cohort-level" or "public" or "literature" or "TCGA" or "GEO" or "cBioPortal" |
| Diagnosis | "morphology-associated" or "research" or "not clinical" |
| Prognosis | "research" or "not clinical" or "morphology-associated" |
| Treatment recommendation | "research" or "not clinical" |

## Claim Linter

The claim linter (`src/mem/governance/claim_linter.py`) automatically scans all outputs for prohibited claims. Any violation blocks final reports and releases.

```bash
python -m mem.cli claim-lint --config configs/base.yaml
```

## Evidence-Linked Exceptions

A prohibited claim may be allowed only with an explicit, evidence-linked exception:

1. The exception must be registered in the citation registry.
2. The exception must include a valid citation.
3. The exception must be approved by the Principal Investigator.
4. The exception must be documented in the run manifest.

## Topology Limitation

> Topology-derived morphology subpopulations are computational descriptors of embedding structure. They are not genomic clones or phylogenetic lineages without paired molecular validation.

## MCDS Limitation

> Exploratory morphology-derived proxy; not molecularly validated.
