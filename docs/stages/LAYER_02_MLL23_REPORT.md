# Layer 01–02 — MLL23 Onboarding, Duplicate Audit and Split Lock (2026-11-14)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Dataset: MLL23 single-cell peripheral blood images (Zenodo record 14277609, v1, CC BY 4.0), 18 cell-type classes. These are cell-*type* labels; no patient diagnosis is attached to any cell. The local "Zenodo Records" folder on the dataset drive is this dataset (per-class counts identical).

## 1. Acquisition and integrity (Colab, T4 runtime, 1 CPU)
- Downloaded the 18 class zips from Zenodo. The first sequential download ran at ~2 MB/s; it was switched to 6 parallel resumable downloads.
- **18/18 zips match the MD5 published on the record** (`MyDrive/MEM/runs/layer02/mll23/md5_check.json`).
- **41,621 images hashed, 0 decode errors** (`scripts/hash_archive_images.py`, sha256 `77a5005d…`; per-class outputs in `…/mll23/hashes/`).

## 2. Near-duplicate audit
`scripts/near_duplicates_gpu.py` @ `3ae20e8` compared **all 866 M pairs** in 550 s (GPU NCC on 32×32 letterbox-trimmed grey + dHash). The first attempt was OOM-killed by a 64-byte-per-pair popcount; it was fixed and re-run.

NCC histogram over [0.80, 1.00] in 0.01 bins: `8.33M, 6.93M, 5.59M, 4.35M, 3.23M, 2.28M, 1.52M, 943k, 540k, 281k, 130k, 52.6k, 18.3k, 5.2k, 1,314, 269, 61, 18, 11, 565`.

Visual calibration (montages via `scripts/near_dup_montage.py`):
| Band | Finding |
|---|---|
| ≥ 0.99 (565 pairs) | same image |
| 0.97–0.99, same class | same cell, slightly shifted (re-capture/re-crop) |
| 0.97–0.98, cross class (all 4 pairs) | different cells |
| 0.93–0.97 (incl. cross class) | different cells |
| dHash ≤ 8 | matched clearly different cells → disabled for MLL23 |

The TXL-PBC threshold (0.915) would have merged ~200k pairs of distinct cells here. Calibration is per dataset.

Rule (`configs/data/mll23_duplicate_rule.json`): group pairs with NCC ≥ 0.97; the 4 cross-class pairs are recorded as not duplicates. Result: 594 pairs ≥ 0.97, 590 same-class, concentrated in normoblast (418) and plasma cell (145): a repeated-capture pattern in those classes. **No label conflicts.**

## 3. Split lock
`scripts/build_folder_label_lock.py`: duplicate groups kept in one partition; class-stratified 70/15/15, seed 42.

| | train | val | test | excluded |
|---|---|---|---|---|
| images | 29,118 | 6,251 | 6,252 | 0 |

590 duplicate groups. Every class has val and test members (smallest: lymphocyte_reactive 23/5/5; lymphocyte_neoplastic 126/27/27).
`membership_hash = 461df9498edae5de9df6699e96f5f10ac600a1e1d58222a405d23d91aa812b51`. Delegated approval recorded in the lock.

**Where the lock lives:** `MyDrive/MEM/runs/layer02/mll23/mll23_membership_lock.json`. It is not committed: it cannot be transferred from Colab to the repository in this setup. It is **deterministic**: rebuilding from the public Zenodo files with the committed scripts and rule reproduces the same membership hash, which is what reports should quote.

## 4. Limitations
- **No patient identifiers** in the release. Independence is image-level, so cells of one patient may sit in different partitions. Accuracy on this split is therefore expected to be optimistic relative to patient-level evaluation; this must be stated wherever MLL23 numbers are reported.
- Duplicates under large shifts or rotations can fall below NCC 0.97.
- Visual verdicts were made by the AI assistant (delegated); no human reviewed individual pairs.

## 5. Status
MLL23 data gates: **REAL_DATA_VALIDATED** (integrity, duplicate audit, lock). Task eligibility: cell-type classification (Layers 05–06), image-level.
