# Real-Data Onboarding Phase 1 Report: AML-Cytomorphology_LMU + C-NMC 2019 (2026-11-11)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

This is **not** a Shared Project Contract stage — the contract's 11 stages (0-10) are complete and `docs/HANDOFF.md` already records that there is no Stage 11. This is explicitly-authorized, user-directed follow-on work: the user supplied 8 already-extracted real dataset folders on their local machine and asked that two of them (AML-Cytomorphology_LMU and C-NMC 2019) be onboarded first, verified, before the remaining 6 are attempted. This report documents that Phase 1 work in full, using the same evidentiary standard as every Stage 0-10 report.

## 1. What was inspected

- The two real, already-extracted dataset folders (read-only; never unzipped, moved, renamed, or modified by any part of this work):
  - `C:\Users\selcia.e\Downloads\PKG - AML-Cytomorphology_LMU\PKG - AML-Cytomorphology_LMU\` — 15 class-code subfolders (`BAS, EBO, EOS, KSC, LYA, LYT, MMZ, MOB, MON, MYB, MYO, NGB, NGS, PMB, PMO`), each containing `<CODE>_%04d.tiff` files. No patient ID or metadata file ships with this release.
  - `C:\Users\selcia.e\Downloads\PKG - C-NMC 2019\PKG - C-NMC 2019\` — `C-NMC_training_data/fold_{0,1,2}/{all,hem}/UID_<patientID>_<imgIdx>_<cellIdx>_{all|hem}.bmp`, plus unlabeled `C-NMC_test_prelim_phase_data/` and `C-NMC_test_final_phase_data/` folders (correctly excluded from labeled ingestion).
- `src/mem/data/adapters.py` (`AMLLMUAdapter`, `CNMCAdapter`, `AML_LMU_CLASS_CODES`, `CNMC_SUFFIX_LABELS`) and `tests/unit/test_real_data_adapters.py` — already implemented and passing before this report was written; not modified in this pass.
- `src/mem/preprocessing/qc.py` (`ImageQC`, `perform_qc`, `qc_passed`, threshold logic in `_check_thresholds`) and `src/mem/preprocessing/pipeline.py::PreprocessingPipeline.run_qc` — the real, existing QC entry point; confirmed via its one other caller (`scripts/run_research_results.py::run_preprocessing_qc`) that `PreprocessingPipeline(stain_mode="raw").run_qc(image_paths)` is the correct, already-established calling convention. No new QC code was written.
- `data/manifests/real_data_phase1/{aml_lmu,cnmc_2019}_manifest.json` and `_split_lock.json`, `outputs/real_data_phase1/{aml_lmu,cnmc_2019}_audit_summary.json` — the manifest/duplicate/split-lock/audit work completed in the prior pass of this same Phase 1 effort, used as this pass's direct input (the `image_path` field in each manifest record points at the real local file).
- `docs/stages/STAGE_9_REPORT.md` / `STAGE_10_REPORT.md` for this report's required structure.

## 2. What was changed and why

| Change | File(s) | Why |
|---|---|---|
| Ran the existing, unmodified `PreprocessingPipeline(stain_mode="raw").run_qc()` against every real image path in both manifests (29,026 real images total: 18,365 LMU + 10,661 C-NMC) | N/A (no code changed — a run, not a code change) | The user's approved scope for this round was "manifest + split-lock + QC" on real data; manifest/split-lock/audit were already done, QC was the one remaining step. |
| Wrote real, non-fabricated QC output | `outputs/real_data_phase1/aml_lmu_qc_summary.{json,csv}`, `outputs/real_data_phase1/cnmc_2019_qc_summary.{json,csv}`, `outputs/real_data_phase1/real_data_phase1_qc_overall_summary.json` | Every row is the literal, un-edited return value of `perform_qc()`/`qc_passed()` run against the real file at `image_path` — no subsampling, no extrapolation, no invented numbers. |
| Appended a short, clearly-delimited "Real-Data Onboarding Phase 1" section to `docs/HANDOFF.md` and `docs/KNOWN_ISSUES.md` (items #85-88), without editing or renumbering any pre-existing entry | `docs/HANDOFF.md`, `docs/KNOWN_ISSUES.md` | Same documentation discipline as every Stage 0-10 report. |

**Not changed:** `src/mem/preprocessing/qc.py`'s threshold constants (see Known Limitation #1 below — a real, surprising result was found and is reported as-is, not "fixed" to produce a more palatable number); the adapters, manifests, split-locks, or audit summaries from the prior pass (all re-used verbatim as this pass's input); anything for the other 6 datasets (explicitly out of scope for this task).

## 3. Commands actually executed (in order)

```
# Confirmed the real QC entry point and its calling convention before writing anything
grep -n "qc\.\|ImageQC\|perform_qc\|qc_passed\|preprocessing_qc" scripts/run_research_results.py src/mem/preprocessing/pipeline.py
# Read src/mem/preprocessing/qc.py and pipeline.py::run_qc in full

# Confirmed cv2 is installed in this environment (real Laplacian/Sobel/HSV path, not the gradient fallback)
python -c "import cv2; print(cv2.__version__)"                         # 5.0.0

# Timed one real image's full QC computation to estimate total wall-clock before committing to a full run
python -c "<perform_qc timing on one real LMU .tiff>"                  # ~0.020s/image compute -> ~10 min estimate for 29k images

# Ran the real QC pipeline against every real image path in both manifests (background job, ~23 min wall-clock total)
python <qc-run script using PreprocessingPipeline(stain_mode="raw").run_qc(paths) in 500-image batches, reading image_path from each manifest record>
# aml_lmu: 18365/18365 done, 690.8s elapsed
# cnmc_2019: 10661/10661 done, 703.0s elapsed

# Investigated the surprising 0% C-NMC pass rate before reporting it, to rule out a loading bug
python -c "
from mem.preprocessing.safe_load import safe_load_image
from mem.preprocessing.qc import perform_qc
img = safe_load_image(r'...fold_0\\all\\UID_11_10_1_all.bmp')
# mode=RGB, size=(450,450), pixel min/max/mean = 0/122/13.9, corner pixel [0,0,0], center pixel [80,34,88]
"
# Confirmed real: C-NMC images are genuine black-background crops with the labeled cell in the center -- not a
# decode/channel bug. The dataset's own pixel statistics, not a pipeline defect, trigger VERY_DARK universally.

# Verified no real image file was copied into the repo and both output directories remain gitignored
git check-ignore -v data/manifests/real_data_phase1/aml_lmu_manifest.json outputs/real_data_phase1/aml_lmu_audit_summary.json
find . -not -path "./.git/*" -iregex ".*\.(tiff|bmp|jpg|jpeg|png)" | grep -v "^\./tests/fixtures\|^\./outputs/research_results"
# (0 real dataset image files found tracked anywhere in the repo tree outside the source folders themselves)

# Final regression check
PYTHONPATH=src python -m pytest -q                                     # 627 passed, 2 skipped, 0 failed, 0 collection errors
```

## 4. Test / QC results

### 4a. Automated test suite
- **627 passed, 2 skipped, 0 failed, 0 collection errors** — identical to the baseline recorded before this QC run started. No test was added, modified, or needed modification for this pass (this was a data-pipeline execution, not a code change).

### 4b. Real QC results (the actual deliverable of this report)

| Dataset | Images QC'd | Load failures | QC passed | QC failed | Pass rate | Wall-clock |
|---|---|---|---|---|---|---|
| `aml_lmu` | 18,365 | 0 | 18,225 | 140 | **99.24%** | 690.8s (~11.5 min) |
| `cnmc_2019` | 10,661 | 0 | 0 | 10,661 | **0.00%** | 703.0s (~11.7 min) |

Flag counts (a record can carry more than one flag; only `VERY_DARK`/`VERY_BRIGHT`/`MOSTLY_BACKGROUND`/`TOO_SMALL_RESOLUTION` are "critical" and cause `qc_passed()` to return `False` — `LOW_BLUR`/`LOW_CONTRAST` are recorded but non-critical):

- **`aml_lmu`**: `LOW_BLUR` 18,256/18,365 (non-critical — does not fail QC), `VERY_BRIGHT` 140/18,365 (critical — these 140 are exactly the 140 QC failures), `LOW_CONTRAST` 1/18,365 (non-critical).
- **`cnmc_2019`**: `VERY_DARK` 10,661/10,661 (critical — 100% of images), `LOW_BLUR` 10,597/10,661 (non-critical), `LOW_CONTRAST` 7,754/10,661 (non-critical).

**Every C-NMC image failed QC, and all 10,661 failures are `VERY_DARK` (mean luma brightness < 30/255).** This was investigated directly (see section 3) rather than taken at face value: the real C-NMC `.bmp` files decode correctly (RGB, 450x450, no load errors) and genuinely have a near-black background with a single bright cell in the frame center (sample image: mean brightness 13.9/255, corner pixel `[0,0,0]`, center pixel `[80,34,88]`). This is a real characteristic of how the C-NMC challenge released its cell crops, not a decode bug or a QC-pipeline defect. It does, however, mean the QC module's current thresholds (`VERY_DARK` at mean brightness < 30, tuned against what LMU's near-white-background crops look like) are **not a meaningful quality filter for a black-background dataset format** — see Known Limitation #1.

No real image file was altered, copied into the repository, or distributed anywhere. `outputs/real_data_phase1/` is covered by `.gitignore:107`; `data/manifests/real_data_phase1/` (already produced in the prior pass, re-used here, untouched) is covered by `.gitignore:32`. Confirmed directly via `git check-ignore -v` and a repo-wide image-extension scan.

## 5. Evidence artifact locations

- `docs/stages/REAL_DATA_PHASE1_REPORT.md` (this file).
- `outputs/real_data_phase1/aml_lmu_qc_summary.json` / `.csv` — per-image QC result (image path, blur score, brightness score, pass/fail, flags) for all 18,365 LMU images.
- `outputs/real_data_phase1/cnmc_2019_qc_summary.json` / `.csv` — same, for all 10,661 C-NMC images.
- `outputs/real_data_phase1/real_data_phase1_qc_overall_summary.json` — the aggregate table in section 4b, machine-readable.
- `data/manifests/real_data_phase1/*_manifest.{json,csv}`, `*_split_lock.json`, `outputs/real_data_phase1/*_audit_summary.json` — the prior pass's manifest/duplicate/split-lock/audit artifacts, unchanged, re-used as this pass's input.
- `docs/HANDOFF.md`, `docs/KNOWN_ISSUES.md` (items #85-88) — updated with a short Phase 1 section.
- All of the above under `data/` and `outputs/` are gitignored; nothing from this pass is committed (`git status --short` shows no new tracked files from this work — the Phase 1 outputs are entirely untracked-and-ignored, not merely unstaged).

## 6. Known limitations and residual risks

1. **The QC module's `VERY_DARK` threshold (mean luma brightness < 30) is not a meaningful quality signal for the C-NMC dataset's black-background crop format**, and currently fails 100% of it. This is a real, now-documented mismatch between a threshold tuned for one dataset's imaging convention (LMU: near-white background) and another's (C-NMC: near-black background), not a pipeline defect. Changing `ImageQC`'s thresholds (e.g., a per-dataset or background-aware threshold) is a code-behavior change outside this report's authorized scope (QC *execution*, not QC *redesign*) and needs separate, explicit authorization — flagged here rather than silently patched.
2. **The 140 LMU QC failures (all `VERY_BRIGHT`) and the universal C-NMC `VERY_DARK` failures have not been visually spot-checked by a human.** This report establishes that the real pipeline genuinely executed and genuinely computed these numbers from genuine image pixels (see section 3's investigation) — it does not establish that every flagged image is actually unusable, or that every passing image is actually usable, for any downstream model.
3. **QC was run read-only and produces no corrected/cleaned image output** — `run_qc()` only scores and flags; nothing downstream (no crop, no normalization, no filtering step) was invoked in this pass, consistent with the user's approved "QC only" scope for this round.
4. **This remains pipeline-mechanics validation, not scientific or clinical validation.** No model was trained, no diagnostic claim is made, and no number in this report supports a clinical conclusion. Per this project's status model: manifest construction, duplicate detection, split-locking, and QC execution against real LMU and C-NMC images are **REAL_DATA_VALIDATED** (the pipeline genuinely ran against real data and produced real, inspected numbers). Any scientific or clinical use of these datasets remains **NOT ESTABLISHED**.
5. **The other 6 user-supplied datasets** (TXL-PBC_Dataset, ALL_IDB1, ALL_IDB2, TCGA-LAML;GEO, Zenodo Records, AML-Cytomorphology_MLL_Helmholtz) **remain entirely untouched** — no adapters, no manifests, nothing run. This was explicitly out of scope for this task, consistent with the user's own "verify 2 first, then expand" plan.
6. **No project-scoped virtualenv exists** — this pass ran against the same ambient Python 3.13.13 as every prior stage (unchanged from all prior reports).

## 7. Stage status

**Real-data pipeline mechanics (manifest, duplicate detection, split-lock, QC execution) for AML-Cytomorphology_LMU and C-NMC 2019: REAL_DATA_VALIDATED.**
**Scientific or clinical conclusions from either dataset: NOT ESTABLISHED.**
**The remaining 6 user-supplied datasets: NOT_STARTED.**

No fabricated counts, hashes, or QC results. The one genuinely surprising number in this report (C-NMC's 0% QC pass rate) was investigated down to individual pixel values before being reported, specifically to rule out a pipeline bug before presenting it as a dataset characteristic.

## 8. Next prerequisites (for whoever continues this, human or AI)

1. **If training or embedding extraction is ever attempted on this real data**, the `VERY_DARK` threshold mismatch (Known Limitation #1) must be resolved first — either by excluding C-NMC from any step that depends on `qc_passed()` gating, or by getting explicit authorization to make `ImageQC`'s thresholds dataset-aware. Silently overriding/ignoring the QC failure would defeat the point of having run it.
2. **Expanding to the other 6 datasets** (per the user's own "verify 2, then expand" plan) should follow the exact same three-part discipline demonstrated here: (a) read-only structural inspection of the real folder layout before writing any adapter code, (b) a real adapter with reject-unknown-rather than default-negative label mapping, tested against synthetic fixtures that mimic the real layout, (c) a real run of manifest-build → duplicate-detection → split-lock → audit → QC against the actual real files, with every number independently spot-checked (not just trusted from a self-report) before being presented as a finding.
3. **TCGA-LAML;GEO has no imaging data at all** (only 3 metadata/clinical JSON/manifest files) — it cannot go through this same image-centric pipeline and needs a different, explicitly-scoped plan if it is ever onboarded.
