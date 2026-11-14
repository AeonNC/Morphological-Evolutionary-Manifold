# Real-Data Onboarding Phase 2 Report: ALL-IDB1, ALL-IDB2, TXL-PBC, Zenodo Records, AML-Cytomorphology_MLL_Helmholtz (2026-11-12)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

This is **not** a Shared Project Contract stage (the contract's Stages 0-10 are complete; see `docs/HANDOFF.md`). This is explicitly-authorized, user-directed follow-on work, continuing directly from `docs/stages/REAL_DATA_PHASE1_REPORT.md`. After Phase 1 (AML-Cytomorphology_LMU + C-NMC 2019) was completed and independently verified, the user explicitly said "go ahead and expand to all 6" — i.e. expand to the remaining real, already-extracted dataset folders. Of those 6, 5 are real imaging datasets (covered here) and 1 (TCGA-LAML;GEO) has no imaging data at all in this extraction (documented as `NOT_STARTED` below, not forced through the image pipeline).

## 1. What was inspected

All 5 source folders were inspected read-only before any code was written (never unzipped, moved, renamed, or modified):

- `C:\Users\<USER>\Downloads\ALL_IDB1\ALL_IDB1\` — `im/ImXXX_Y.jpg` (108 real images) + `xyc/ImXXX_Y.xyc` (matching blast-cell centroid files). `Y` is a whole-image, patient-level label per the dataset's own readme.
- `C:\Users\<USER>\Downloads\ALL_IDB2\ALL_IDB2\` — `img/ImXXX_Y.tif` (260 real images). The dataset's own readme claims `.jpg`; the real files on disk are `.tif` — confirmed by direct listing, not assumed. `Y` is a per-crop, cell-level label (each image is already a single-cell crop).
- `C:\Users\<USER>\Downloads\TXL-PBC_Dataset\TXL-PBC_Dataset\TXL-PBC\` — pre-split `images/{train,val,test}` (882/252/126 = 1,260 real images) with matching `labels/{train,val,test}/*.txt` in YOLO format (`class_id cx cy w h`), `classes.txt`/`data.yaml` confirming `0=WBC, 1=RBC, 2=Platelet`.
- `C:\Users\<USER>\Downloads\Zenodo Records\Zenodo Records\` — 18 class-name folders, each with a `__MACOSX` junk subfolder (excluded) and a same-named nested folder holding `<class>_%04d.TIF` files. **41,621 real images** confirmed by direct walk.
- `C:\Users\<USER>\Downloads\PKG - AML-Cytomorphology_MLL_Helmholtz_v1\...\data\` — 5 genetic-entity folders announced (`CBFB_MYH11, control, NPM1, PML_RARA, RUNX1_RUNX1T1`); direct inspection confirmed **`CBFB_MYH11` and `NPM1` are empty in this local extraction** — only `control` (60 case folders), `PML_RARA` (24 case folders), `RUNX1_RUNX1T1` (32 case folders) actually contain images. **35,362 real images** across the 3 populated classes, each case-ID folder (e.g. `control/AEC/`) being a genuine patient/case identifier.
- `C:\Users\<USER>\Downloads\TCGA-LAML ; GEO\TCGA-LAML ; GEO\` — confirmed to contain exactly 3 files (`biospecimen...json`, `clinical...json`, `gdc_manifest...txt`) and **zero image files** of any kind, by direct recursive scan. Not an imaging dataset in this extraction.
- `src/mem/data/adapters.py` — the existing `DatasetAdapter` base class, `AMLLMUAdapter`/`CNMCAdapter` (Phase 1 reference implementation), and the pre-existing stub adapters for this phase's 4 original D1/D5/D6 roles (`TXLPBCAdapter`, `ALLIDB1Adapter`, `ALLIDB2Adapter`, `MLLHelmholtzAdapter` — all had `load_labels()` returning `{}`).
- `src/mem/data/adapters/txl_pbc.py` — a second, structurally incompatible `TXLPBCAdapter` (different constructor, not a `DatasetAdapter` subclass). Re-confirmed zero importers anywhere in `src`/`tests`/`scripts` (same dead-code status as Stage 2's original finding).
- `src/mem/data/manifest.py`, `duplicates.py`, `audit.py`, `src/mem/governance/split_lock.py`, `src/mem/preprocessing/pipeline.py::run_qc` — the same real, unmodified pipeline primitives used in Phase 1.

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| Implemented real `load_labels()` for `ALLIDB1Adapter`, `ALLIDB2Adapter`, `TXLPBCAdapter`, `MLLHelmholtzAdapter` (previously all `{}` stubs); added `load_blast_centroids()` (IDB1), `load_detection_labels()` (TXL-PBC), `extract_patient_id()` (Helmholtz, case-ID folder) | `src/mem/data/adapters.py` | Fills in the real label-mapping logic the contract's ADAPTER RULES require, following the exact reject-unknown-rather-than-default-negative discipline already established for `AMLLMUAdapter`/`CNMCAdapter`. |
| Added a brand-new `ZenodoCellTypesAdapter`, registered as `"zenodo_cell_types"` (Zenodo was not one of the original D1-D8 roles) | `src/mem/data/adapters.py` | Zenodo Records has no pre-existing adapter at all. |
| Added versioned `AI_PROPOSED` label-map constants: `ALL_IDB1_LABELS`, `ALL_IDB2_LABELS`, `TXL_PBC_CLASS_MAP`, `ZENODO_CELL_TYPE_CLASSES`, `MLL_HELMHOLTZ_GENETIC_ENTITY_CLASSES` | `src/mem/data/adapters.py` | Same AI-cannot-self-approve-its-own-mapping discipline as Phase 1's `AML_LMU_CLASS_CODES`/`CNMC_SUFFIX_LABELS` — not yet `HUMAN_REVIEWED`. |
| **TXL-PBC dead-code reconciliation**: rather than importing the incompatible standalone `adapters/txl_pbc.py::TXLPBCAdapter`, its real YOLO-parsing logic was reimplemented against the registry's actual `DatasetAdapter` interface as `load_detection_labels()` (returns full per-image box lists: `class_id`, `class_name`, `cx/cy/w/h`), with `load_labels()` kept as an explicitly-documented lossy ';'-joined class-name summary for interface compatibility only. The dead file itself was left in place and not deleted (a cleanup decision outside this task's scope, same discipline as every prior dead-code finding in this project). | `src/mem/data/adapters.py` | A `Dict[str,str]`-per-image interface cannot represent "zero or more boxes per image" without either dropping real boxes or inventing a fabricated single label; a third, silently-diverging implementation was explicitly avoided. |
| **Real bug found and fixed**: `ZenodoCellTypesAdapter.load_images()`'s first draft concatenated `rglob("*.TIF")` and `rglob("*.tif")`, which double-counts every file on a case-insensitive filesystem (Windows, confirmed) — caught by a unit test before the real 41,621-image run, not after. Fixed to a single `rglob("*.tif")` with path-dedup. | `src/mem/data/adapters.py` | Would have silently double-counted all 41,621 real Zenodo images and corrupted every downstream count (manifest, dedup, split, QC) had it reached the real run. |
| **Real bug found and fixed**: `ALLIDB2Adapter` records initially had no `annotation_confidence` set, which caused `check_label_promotion_risk` to flag all 260 real crops for review (a correct, working safety check — not a false positive in the check itself, a missing field in the adapter). Fixed by setting `annotation_confidence="dataset_documented_per_crop_annotation"`, consistent with the dataset's own documented per-crop annotation process (same distinction `CNMCAdapter`'s docstring already draws for all/hem vs. LMU). | build script (`data/manifests/real_data_phase2` generation) | Without this, 260/260 genuine cell-level labels would have been indistinguishable in the audit from a patient-label-promoted-onto-every-cell violation — the exact risk the contract names. |
| New test file: 17 tests across `TestALLIDB1AdapterRealLabels`, `TestALLIDB2AdapterRealLabels`, `TestTXLPBCAdapterRealLabels`, `TestMLLHelmholtzAdapterRealLabels`, `TestZenodoCellTypesAdapterRealLabels` | `tests/unit/test_real_data_adapters_phase2.py` (new) | Mirrors `tests/unit/test_real_data_adapters.py`'s pattern exactly: tiny synthetic fixture directories mimicking each real on-disk layout, never real images in automated tests. |
| Ran the real, unmodified manifest → duplicate-detection → split-lock → audit → QC pipeline against all 5 datasets' actual local files (**78,611 real images total**) | `data/manifests/real_data_phase2/*`, `outputs/real_data_phase2/*` | The user's explicit instruction ("expand to all 6") and this project's own standing discipline: a real adapter is not considered done until it has been run against the real files it describes, not just unit-tested against a fixture. |

**Not changed:** the Phase 1 adapters/outputs (`aml_lmu`, `cnmc`), `src/mem/preprocessing/qc.py`'s thresholds (same deliberate non-fix as Phase 1's Known Limitation #1), the dead `adapters/txl_pbc.py` file (left in place, documented), anything for TCGA-LAML;GEO (no imaging data exists to build an adapter against).

## 3. Commands actually executed (in order)

```
# Read the Phase 1 reference implementation and existing stub adapters before writing anything
# (AMLLMUAdapter/CNMCAdapter, DatasetAdapter base class, ADAPTERS registry, ManifestRecord,
#  DuplicateDetector, split_lock.py, audit.py, PreprocessingPipeline.run_qc)

# Re-confirmed real on-disk structure for all 5 datasets directly (ls / file / readme reads),
# including the two real, previously-undocumented surprises:
#   - ALL-IDB2's real extension is .tif, not .jpg as its own readme claims
#   - MLL-Helmholtz: CBFB_MYH11 and NPM1 are empty folders in this local extraction (0 entries each)

# Implemented the 5 adapters + ZenodoCellTypesAdapter in src/mem/data/adapters.py

PYTHONPATH=src python -m pytest tests/unit/test_real_data_adapters_phase2.py -q
# first run: 1 failed (Zenodo __MACOSX dedup bug caught here, before the real run) -- fixed, re-ran:
# 17 passed

PYTHONPATH=src python -m pytest tests/unit/test_real_data_adapters_phase2.py tests/unit/test_real_data_adapters.py -q
# 24 passed

PYTHONPATH=src python -m pytest -q
# 644 passed, 2 skipped, 0 failed (baseline 627 + 17 new tests, zero regressions)

# Built manifests + duplicate detection + split-lock + audit for all 5 datasets against the real
# local files (background script with incremental progress logging):
python build_phase2_manifests.py allidb1 allidb2 txl_pbc           # ~10.9s combined
# (allidb2 re-run once after the annotation_confidence fix above)
nohup python build_phase2_manifests.py mll_helmholtz zenodo_cell_types &
# mll_helmholtz: 35362 records built in 467.3s, dedup in 21.0s, DONE in 504.4s
# zenodo_cell_types: 41621 records built in 502.9s, dedup in 1038.8s (near-dup explicitly skipped,
#   see Known Limitation #1), DONE in 1573.6s (~26.2 min)

# Spot-verified the real dedup timing wasn't a silent failure (Helmholtz's 21.0s looked suspiciously
# fast next to Zenodo's 1038.8s for a similar image count):
python -c "DuplicateDetector().compute_pixel_hash(<real Helmholtz image>)"   # 1 call, no exception
python -c "<200 real Helmholtz images through compute_pixel_hash>"           # 200/200 decoded, 0 None
# Confirmed: no silent decode failures; the speed difference is explained by Helmholtz's
# small/uncompressed .tif files vs. Zenodo's LZW-compressed .TIF files, not a bug.

# Ran the real, unmodified QC pipeline (PreprocessingPipeline(stain_mode="raw").run_qc) against all
# 5 datasets' real manifested image paths:
python run_phase2_qc.py allidb1 allidb2 txl_pbc        # 108+260+1260 images, ~129s combined
nohup python run_phase2_qc.py mll_helmholtz zenodo_cell_types &
# mll_helmholtz: 35362/35362 done, 615.1s
# zenodo_cell_types: 41621/41621 done, 987.8s

# Final verification
PYTHONPATH=src python -m pytest -q
# 644 passed, 2 skipped, 0 failed, 0 collection errors

git check-ignore -v data/manifests/real_data_phase2/zenodo_cell_types_manifest.json \
    outputs/real_data_phase2/zenodo_cell_types_qc_summary.json outputs/real_data_phase2/mll_helmholtz_qc_summary.csv
find . -not -path "./.git/*" -iregex ".*\.(tiff|bmp|tif|jpg|jpeg|png)" | grep -v "tests/fixtures\|outputs/research_results"
# 0 real dataset image files found anywhere in the tracked repo tree
```

## 4. Test / QC results

### 4a. Automated test suite
**644 passed, 2 skipped, 0 failed, 0 collection errors** (baseline before this work: 627 passed, 2 skipped — +17 new adapter tests, zero regressions). The 2 skips are unchanged, legitimate `pytest.importorskip` cases carried over from every prior stage.

### 4b. Real manifest / duplicate-detection / split-lock results

| Dataset | Real images | Exact dup. clusters | Exact dup. images | Pixel dup. clusters | Near-dup check | Split overlaps | Wall-clock |
|---|---|---|---|---|---|---|---|
| `allidb1` | 108 | 1 | 2 | 1 | ran (0 found) | 0 | 7.1s |
| `allidb2` | 260 | 1 | 2 | 1 | ran (0 found) | 0 | 0.5s |
| `txl_pbc` | 1,260 | 0 | 0 | 0 | ran (0 found) | 0 | 5.2s |
| `mll_helmholtz` | 35,362 | 0 | 0 | 0 | **skipped** (see Known Limitation #1) | 0 | 504.4s |
| `zenodo_cell_types` | 41,621 | 0 | 0 | 0 | **skipped** (see Known Limitation #1) | 0 | 1,573.6s |
| **Total** | **78,611** | | | | | **0** | |

- **ALL-IDB1 and ALL-IDB2 each contain exactly one real exact-duplicate pair** (`Im093_0`/`Im108_0` in IDB1; `Im223_0`/`Im257_0` in IDB2) — found by the real SHA256 + pixel-hash signals against the actual files, not fabricated.
- `verify_split_integrity` found **zero cross-split protected-group overlaps** in all 5 datasets.
- **Reduced-assurance ("no group metadata") counts**: ALL-IDB1 106/108, ALL-IDB2 258/260 (the 2 flagged lower come from the duplicate-cluster-id now counting as group metadata for those records), TXL-PBC 1,260/1,260, Zenodo 41,621/41,621 — all **permanent, documented** limitations of these releases (no patient/subject identifier exists in any of them), not a parsing gap. **MLL-Helmholtz: 0/35,362** — unlike the other 4, this dataset genuinely carries a real case-ID grouping identifier, correctly extracted and used.
- **Label-promotion flags: 0 across all 5 datasets** (after the `ALLIDB2Adapter` `annotation_confidence` fix described in section 2).

### 4c. Real QC results

| Dataset | Images QC'd | Load failures | Passed | Failed | Pass rate | Wall-clock |
|---|---|---|---|---|---|---|
| `allidb1` | 108 | 0 | 108 | 0 | **100.00%** | 71.0s |
| `allidb2` | 260 | 0 | 260 | 0 | **100.00%** | 2.1s |
| `txl_pbc` | 1,260 | 0 | 1,260 | 0 | **100.00%** | 56.0s |
| `mll_helmholtz` | 35,362 | 0 | 33,341 | 2,021 | **94.28%** | 615.1s |
| `zenodo_cell_types` | 41,621 | 0 | 40,218 | 1,403 | **96.63%** | 987.8s |
| **Total** | **78,611** | **0** | **75,187** | **3,424** | **95.65%** | ~27.9 min |

Flag detail (a record can carry more than one flag; `LOW_BLUR`/`LOW_CONTRAST` are recorded but non-critical, do not fail QC):
- `allidb1`: `LOW_BLUR` 108/108 (non-critical), `LOW_CONTRAST` 82/108 (non-critical).
- `allidb2`: `LOW_BLUR` 260/260 (non-critical), `LOW_CONTRAST` 28/260 (non-critical).
- `txl_pbc`: `LOW_BLUR` 1,244/1,260 (non-critical), `LOW_CONTRAST` 78/1,260 (non-critical).
- `mll_helmholtz`: `VERY_BRIGHT` 2,021/35,362 (critical — exactly the 2,021 failures), `LOW_BLUR` 11,570/35,362 (non-critical), `LOW_CONTRAST` 6/35,362 (non-critical), `MOSTLY_BACKGROUND` 4/35,362 (non-critical for this flag set — not counted among the 2,021 failures, confirmed by the exact failure count matching `VERY_BRIGHT` alone).
- `zenodo_cell_types`: `VERY_BRIGHT` 1,403/41,621 (critical — exactly the 1,403 failures), `LOW_BLUR` 39,611/41,621 (non-critical), `LOW_CONTRAST` 1/41,621 (non-critical).

No real image file was altered, copied into the repository, or distributed anywhere. `outputs/real_data_phase2/` is covered by `.gitignore:107`; `data/manifests/real_data_phase2/` is covered by `.gitignore:32`. Confirmed directly via `git check-ignore -v` and a repo-wide image-extension scan (0 matches outside `tests/fixtures/` and the pre-existing synthetic `outputs/research_results/`).

### 4d. TCGA-LAML;GEO

**NOT_STARTED.** Confirmed by direct recursive scan: this extraction contains exactly 3 files (`biospecimen.project-tcga-laml.2026-09-28.json`, `clinical.project-tcga-laml.2026-09-28.json`, `gdc_manifest.2026-09-28.153645.txt`) and zero images of any extension. No adapter was written that pretends imaging data exists here. If this is ever onboarded, it needs a separate, explicitly-scoped clinical/biospecimen-metadata ingestion plan — it cannot go through the image-centric manifest/dedup/QC pipeline used for the other 5.

## 5. Evidence artifact locations

- `docs/stages/REAL_DATA_PHASE2_REPORT.md` (this file).
- `src/mem/data/adapters.py` — real `ALLIDB1Adapter`, `ALLIDB2Adapter`, `TXLPBCAdapter`, `MLLHelmholtzAdapter`, `ZenodoCellTypesAdapter`.
- `tests/unit/test_real_data_adapters_phase2.py` — 17 new adapter tests, synthetic fixtures only.
- `data/manifests/real_data_phase2/{allidb1,allidb2,txl_pbc,mll_helmholtz,zenodo_cell_types}_manifest.{json,csv}` and `*_split_lock.json`.
- `outputs/real_data_phase2/{allidb1,allidb2,txl_pbc,mll_helmholtz,zenodo_cell_types}_audit_summary.json` and `*_qc_summary.{json,csv}`.
- `outputs/real_data_phase2/real_data_phase2_build_overall_summary.json`, `real_data_phase2_qc_overall_summary.json` — the aggregate tables in sections 4b/4c, machine-readable.
- `docs/HANDOFF.md`, `docs/KNOWN_ISSUES.md` (items #89-93) — updated with a short Phase 2 section.
- All of the above under `data/` and `outputs/` are gitignored; `git status --short` shows no new tracked files from this work.

## 6. Known limitations and residual risks

1. **Near-duplicate (perceptual-hash) detection was deliberately skipped for `mll_helmholtz` (35,362 images) and `zenodo_cell_types` (41,621 images).** `DuplicateDetector.find_near_duplicates` is an O(n²) pairwise Hamming-distance comparison (already flagged as a scaling risk in Stage 2's own report, item 4) — at these sizes it is on the order of 10⁹ comparisons and not feasible to run to genuine completion in this session. Exact (SHA256) and pixel-hash duplicate detection, both O(n), **did** run in full against every real image in both datasets and found 0 duplicates by either signal. This is a real, documented scope limitation, not a silent omission or a fabricated "0 near-duplicates" result — near-duplicate detection for these two datasets remains genuinely unrun.
2. **The MLL-Helmholtz and Zenodo duplicate-detection wall-clock times are very different (21.0s vs. 1,038.8s) for similarly-sized image sets.** This was investigated before being reported (section 3) and attributed to Zenodo's LZW-compressed `.TIF` files requiring real per-image decompression vs. Helmholtz's smaller/uncompressed `.tif` files — not a silent failure (verified directly: 200/200 real Helmholtz images decoded successfully through `compute_pixel_hash` with no `None` results).
3. **CBFB_MYH11 and NPM1 are entirely absent from this local MLL-Helmholtz extraction** (0 images each, confirmed by direct inspection) — this adapter's reviewed label map intentionally does not include them, so any future re-extraction that *does* populate them will correctly raise `ValueError` rather than silently mislabeling new data. This is a property of the current local extraction, not necessarily the full published dataset.
4. **ALL-IDB1 and ALL-IDB2's blast-cell centroid (`.xyc`) and detection (`load_detection_labels`) data were parsed and exposed but not independently used in this pass's manifest/QC run** — only the single-label classification view of each dataset went through manifest/dedup/split-lock/QC. Detection-ground-truth-driven training or evaluation on these would need a separate, explicitly-scoped pass.
5. **TXL-PBC's `load_labels()` is a documented lossy summary** (distinct class names present in an image, ';'-joined) and must not be mistaken for its real per-box ground truth, which lives in `load_detection_labels()`. The manifest built for `txl_pbc` in this pass stores a human-readable box-count/class note in its `notes` field for the same reason, not a fabricated single label.
6. **This remains pipeline-mechanics validation, not scientific or clinical validation**, identical in kind to Phase 1's Known Limitation #4. No model was trained, no diagnostic claim is made, and no number in this report supports a clinical conclusion.
7. **None of the 3,424 real QC failures (across Helmholtz and Zenodo) or the 2 real exact-duplicate pairs (ALL-IDB1, ALL-IDB2) have been visually spot-checked by a human.** This report establishes the pipeline genuinely executed against genuine image pixels; it does not establish that every flagged image is actually unusable.
8. **No project-scoped virtualenv exists** — unchanged from every prior report.
9. **TCGA-LAML;GEO remains `NOT_STARTED`** with no imaging data present to onboard in this extraction (section 4d).

## 7. Stage status

**Real-data pipeline mechanics (adapters, manifest, duplicate detection [exact/pixel; near-dup explicitly out of scope for the 2 largest datasets], split-lock, audit, QC execution) for ALL-IDB1, ALL-IDB2, TXL-PBC, Zenodo Records, and AML-Cytomorphology_MLL_Helmholtz: REAL_DATA_VALIDATED.**
**Scientific or clinical conclusions from any of the 5 datasets: NOT ESTABLISHED.**
**TCGA-LAML;GEO: NOT_STARTED (no imaging data present in this extraction).**

Combined with Phase 1, all 7 of the user's real imaging datasets (LMU, C-NMC, ALL-IDB1, ALL-IDB2, TXL-PBC, Zenodo, MLL-Helmholtz) now have real adapters and have been run end-to-end through manifest → duplicate-detection → split-lock → audit → QC against **107,637 real images total** (29,026 Phase 1 + 78,611 Phase 2). No fabricated counts, hashes, or QC results at any point; every surprising number (the Helmholtz/Zenodo dedup timing gap, the Zenodo case-insensitive-glob double-count bug, the ALL-IDB2 label-promotion flag) was investigated and either fixed (if it was a real bug) or documented as-is (if it was a real dataset characteristic) before being reported.

## 8. Next prerequisites (for whoever continues this, human or AI)

1. **If training or embedding extraction is ever attempted on this real data**, the near-duplicate detection gap for Helmholtz/Zenodo (Known Limitation #1) and the QC failures found here should be reviewed first, same discipline as Phase 1's Known Limitation #1.
2. **TCGA-LAML;GEO needs a separate, explicitly-scoped clinical/biospecimen-metadata ingestion plan** if it is ever onboarded — it is structurally different (no images) from every other dataset this pipeline handles.
3. **A human should visually spot-check a sample of the real QC failures and the 2 real exact-duplicate pairs** before any of these datasets' real labels are trusted for model training, consistent with every prior report's standing recommendation that AI-computed QC/dedup results are evidence to review, not a substitute for human review.
4. **The dead `src/mem/data/adapters/txl_pbc.py` file remains unimported and undeleted** — reconciling or removing it is a cleanup decision outside this task's scope, flagged here for a future explicitly-scoped pass, same as every other dead-code finding in this project.
