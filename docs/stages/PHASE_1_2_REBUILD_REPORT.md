# Phase 1/2 Rebuild — Dataset Adapters (2026-11-14)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Branch: `phase1-2-rebuild` (from `main` @ `2b4ba8c`).

## 1. Why

`main` contained placeholder adapters (`load_labels()` returned `{}`; the C-NMC
adapter did not look for `.bmp`; `WBCAttAdapter.load_images` returned `None`).
The real adapters and build/QC scripts used for the 11–13 Nov Phase 1/2 runs were
never committed. Their reports are archived, unverified, in
`docs/archive/real_data_phase1_2/`. This branch rebuilds the adapters.

## 2. What changed

- `src/mem/data/adapters.py`: real adapters for AML-LMU, C-NMC 2019, ALL-IDB1,
  ALL-IDB2, TXL-PBC, MLL-Helmholtz and a new `ZenodoCellTypesAdapter`. WBCAtt and
  mixed-leukemia adapters fail closed. Rules: original labels retained; unknown or
  malformed labels rejected with a reason (`adapter.rejected`); dataset-namespaced
  group ids with explicit `None` when absent; patient-level entity never promoted
  to a cell label; official splits kept in `notes`, not in `split`.
- `tests/unit/test_real_data_adapters.py`: 24 tests, synthetic fixtures only.

## 3. Commands actually run

```
python -m pytest -q tests/unit/test_real_data_adapters.py tests/redteam/test_data_governance.py
# 42 passed (first run: 2 failed -> adapter omitted explicit-null fields; adapter fixed, tests unchanged)
# after C-NMC fix: tests/unit/test_real_data_adapters.py 24 passed
python -I mirror_check.py <mirror> <repo>   # see §4
```

The full suite was **not** run (this workspace has no PyTorch). Not executed here:
everything outside the two files above.

## 4. Real-layout check

Method: the file listing of every dataset archive on the project's dataset drive
was exported; the tree was recreated with zero-byte placeholder images, and the
small real label files (TXL-PBC YOLO `.txt`, ALL-IDB1 `.xyc`) were extracted
verbatim. Adapters were run on that tree. **Image contents were not read**, so
this validates parsing against real layouts, not hashes, duplicates or QC.

| Dataset | Records | Rejected | Patients | Labels (original) |
|---|---|---|---|---|
| AML-LMU | 18,365 | 0 | none in release | 15 codes (NGS 8,484 … LYA 11) |
| C-NMC 2019 (training folds) | 10,661 | 0 | 73 (47 `all`, 26 `hem`; none in both) | all 7,272 / hem 3,389 |
| ALL-IDB1 | 108 | 0 | none | image-level: 49 with blast / 59 without; 510 centroids |
| ALL-IDB2 | 260 | 0 | none | blast 130 / non-blast 130 |
| TXL-PBC | 1,260 | 0 | none | 18,143 boxes (WBC 1,298 / RBC 16,302 / platelet 543); official 882/252/126 |
| MLL-Helmholtz | 35,362 | 0 | 94 | control 20,305 (60 pts) / RUNX1_RUNX1T1 14,403 (32) / PML_RARA 654 (2) — **validate() BLOCKS** |
| Zenodo cell types | 41,621 | 0 | none | 18 classes |

C-NMC and TXL-PBC totals agree with the archived Phase 1 report and the TXL-PBC README.

## 5. Findings

1. **MLL-Helmholtz download is incomplete (blocking).** 320 `*.partial` /
   `*.aspera-ckpt` leftovers (160 interrupted images, starting at
   `data/PML_RARA/YST/image_246.tif`). PML_RARA has only 2 patients versus 32 and
   60 for the other folders, consistent with a transfer that stopped part-way.
   Whether further entity folders exist in the official release is **UNKNOWN**
   here; verify against the official dataset page. The archived Phase 2 report
   marked this dataset validated without noticing. Re-download before any use.
2. **C-NMC lowercase donor id.** One healthy donor is spelled `UID_h3_*` (36 images,
   fold_2/hem); no `H3` exists. Accepted and kept verbatim (`cnmc:h3`).
3. **No patient ids** for AML-LMU, ALL-IDB1/2, TXL-PBC and Zenodo. Splits for these
   are image-level at best (reduced assurance), and this must be disclosed.
4. **ALL-IDB2 crops may derive from ALL-IDB1 images**: treat as overlapping until
   ancestry is audited. Both are external-evaluation-only.
5. **TXL-PBC pools BCCD, BCDD, PBC, Raabin-WBC**: overlap with PBC/WBCAtt-derived
   data must be audited before cross-dataset evaluation. Licence file: MIT.
6. **Zenodo collection**: originating record (DOI, version, licence) is not in the
   archive: UNKNOWN until filled in.
7. **WBCAtt is not in the dataset store.**

## 6. Status

- Adapters: **SYNTHETIC_VALIDATED**; parsing checked against real archive layouts.
- Manifest hashing, duplicate detection, split locking, QC on real images:
  **NOT_STARTED** on this branch (archived results remain unverified).
- MLL-Helmholtz: **BLOCKED** (incomplete download).

## 7. Next bounded task

Build manifests on the real images on the dataset machine (hashing can read
directly from the archives; no extraction needed), run exact/pixel duplicate
detection, compare manifest hashes with the archived split locks, then lock
splits. Prerequisites: decision on MLL re-download; Zenodo source metadata;
human sign-off for split locks.
