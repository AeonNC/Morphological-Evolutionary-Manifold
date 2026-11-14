# Layer 03 — YOLO Cell Localisation on TXL-PBC: Data Gates and Training Harness (2026-11-14)

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

WBC/RBC/platelet boxes are cell-type localisation only; no disease interpretation.

## 1. Inspected
`src/mem/detection/{backend,training_gate,weights_provenance}.py`, `src/mem/governance/split_lock.py`,
`configs/detector/yolo11n.yaml`, `notebooks/colab_detector_launcher.ipynb`, the TXL-PBC archive
(listing, `classes.txt`, `data.yaml`, `LICENSE.txt`, `README.md`, all 1,260 images and labels).

## 2. Changed and why

| File | Why |
|---|---|
| `scripts/hash_archive_images.py` | Hash images inside a zip (file SHA-256, decoded-RGB SHA-256, dHash) without extracting. |
| `scripts/ncc_pairs.py` | Near-duplicate verification (32×32 grey NCC, letterbox-trimmed). Exact code that was executed. |
| `configs/data/txl_pbc_duplicate_adjudication.json` | Rule, thresholds, 17 visual verdicts, limitations. |
| `src/mem/detection/membership_lock.py` | Record-level membership lock. The existing `SplitLock` stores no membership, so it cannot prove partition membership. |
| `scripts/build_txl_pbc_lock.py` | Builds the sealed lock from measured artifacts only. |
| `configs/data/locks/txl_pbc_membership_lock.json` | Sealed TXL-PBC lock, **unapproved**. |
| `configs/data/source_registry/txl_pbc.json` | Source record: licence MIT (from `LICENSE.txt`); URL/version UNKNOWN; **PENDING**. |
| `scripts/approve_detector_data.py` | Records a named human's approval of an exact `membership_hash`. |
| `src/mem/detection/yolo_dataset.py` | Builds the YOLO folder only from locked members, re-hashing each file; no test split unless explicitly requested. |
| `src/mem/detection/train_run.py` | Gated, resumable training; val-based selection; run manifest; one-time, logged test evaluation. |
| `notebooks/colab_layer03_yolo_txl_pbc.ipynb` | Colab runner (pinned commit; keeps Colab's own torch). |
| `tests/unit/test_detector_training_gates.py` | 15 tests (fake YOLO; no Ultralytics/GPU). |

## 3. Commands actually run
```
# on the dataset machine (Linux shell, reading the zip; no extraction)
python -I hash_archive_images.py TXL-PBC_Dataset.zip image_hashes.jsonl --prefix TXL-PBC_Dataset/TXL-PBC/images/
#  -> 1,260 images, 0 errors, 4.1 s; archive sha256 6e820215...c5c5d
python -I ncc_pairs.py TXL-PBC_Dataset.zip TXL-PBC_Dataset/TXL-PBC/images/ ncc_pairs.json
# here
python scripts/build_txl_pbc_lock.py image_hashes.jsonl ncc_pairs.json configs/data/txl_pbc_duplicate_adjudication.json configs/data/locks/txl_pbc_membership_lock.json
python -m pytest -q tests/unit/test_detector_training_gates.py tests/unit/test_real_data_adapters.py tests/redteam/test_data_governance.py
# 58 passed (two earlier failures were test bugs: a tmp-path containing "test", and a seal() call outside pytest.raises; both corrected, assertions unchanged in intent)
```
Not executed: **any YOLO training or evaluation** (no GPU or Ultralytics in either available environment); the full test suite (no PyTorch here; the notebook runs it on Colab and saves the log).

## 4. Duplicate audit result (TXL-PBC)
- Exact file duplicates: **0**. Pixel-identical duplicates: **0**.
- Near-duplicates: 17 groups (same microscope field re-encoded, recoloured, rescaled or letterboxed). Seven of them span the official partitions: **6 train↔val, 1 train↔test**.
- Policy: keep the official split; keep the train copy; exclude the val/test copy.
- Locked counts: **train 882 / val 246 / test 125 / excluded 7**. `membership_hash = 99a254e4e8d52716c6235b3e8f3c06dae7b9447fab72853c3da0ef020f9d493d`.
- The archived Phase 2 report and the earlier `PROJECT.ipynb` YOLO11s result (test mAP@0.5 0.986) used the official split **with these leaks**; that number should not be reported as a clean held-out result.

## 4b. Baseline training run (executed 2026-11-14, Colab)

Run `txl_yolo11s_seed42_e100` — persistent artifacts in the project Google Drive at `MyDrive/MEM/runs/layer03/txl_yolo11s_seed42_e100/` (run_manifest.json, val/test metrics, weights, test_access_log.jsonl, recall_val/).

| Item | Value |
|---|---|
| Code commit (training) | `eea655628417d8c4e1b0c35f9285ecd3688949cb` (recall analysis at `e700f7c`) |
| Environment | Tesla T4; Python 3.13.16; torch 2.14.1+cu130; ultralytics 8.4.175; CUDA 13.0 |
| Data | lock `99a254e4…`; TXL-PBC re-packed from github.com/lugan113/TXL-PBC_Dataset @ `fd9aadd`; 1,260/1,260 image hashes match the lock |
| Pretrained weights | `yolo11s.pt` from Ultralytics assets release v8.4.0, sha256 `85a76fe8…502d5` (trust on first use) |
| Settings | 100 epochs, imgsz 640, batch 16, patience 30, seed 42, deterministic; optimizer `auto` → AdamW lr 0.001429 (the config's AdamW/lr 0.001 was **not** passed through — recorded deviation) |
| Wall time | 05:49 → 06:22 UTC (34 min) |
| Selected checkpoint | `best.pt` sha256 `3d399778…899b` (Ultralytics val fitness) |
| Config hash | `eecd7191…249d` |

**Validation (246 images, 3,660 boxes), Ultralytics evaluator:** mAP@0.5:0.95 **0.869**, mAP@0.5 **0.987**, mAP@0.75 0.957, precision 0.977, recall 0.957. Per-class mAP@0.5:0.95: WBC 0.905, RBC 0.905, platelet 0.796.

**Detector recall on val** (conf 0.25, IoU 0.5, same-image same-class one-to-one matching): overall 3,607/3,660 = **0.986**; **WBC 250/251 (0.996)**; RBC 3,250/3,297 (0.986); platelet 107/112 (0.955). 53 missed boxes, 1 of them WBC (crops in `recall_val/val_missed_wbc/`).

**Locked test (125 images, 1,863 boxes; evaluated once, access logged at 2026-11-14T06:39:32Z, requested by the AI assistant under the recorded delegation):** mAP@0.5:0.95 **0.878**, mAP@0.5 **0.989**, mAP@0.75 0.970, precision 0.974, recall 0.971. Per class: WBC (130 boxes) P 0.995 / R 1.000 / mAP@0.5:0.95 0.886; RBC (1,684) 0.909; platelet (49 boxes in 34 images) 0.839.

Interpretation limits: single seed; no confidence intervals computed yet; image-level independence only (no patient/slide ids); small platelet count; test images come from the same four pooled public sources as training, so this is **internal** held-out evaluation, not external validation. Ultralytics removed exact repeated label rows in 4 train/val files and 1 test file (logged).

## 5. Limitations and residual risks
- Visual duplicate verdicts were made by the AI assistant and need human confirmation.
- Duplicates under large crops/shifts can evade both signals. Independence is image-level only (no patient/slide ids).
- Overlap between TXL-PBC (built from BCCD, BCDD, PBC, Raabin-WBC) and PBC/WBCAtt-derived datasets is not assessed.
- Weights provenance is trust-on-first-use: the hash is recorded at acquisition, not checked against a prior approved hash.
- Lock and approval hashes detect change; they do not authenticate against someone who can rewrite both.
- Metric reporting uses the Ultralytics evaluator (COCO-style mAP@0.5:0.95 and mAP@0.5); the repo's custom 11-point AP is not used for benchmark numbers.
- The previous `compute_selection_bias_report` inflated recall (cross-image, many-to-one matching); fixed before the recall numbers above were produced.

## 6. Status
- Data gates for TXL-PBC: **REAL_DATA_VALIDATED** (lock sealed; delegated approval recorded in docs/DECISIONS.md).
- Training harness: **SYNTHETIC_VALIDATED** (fake backend).
- YOLO11s baseline on real data: **REAL_DATA_VALIDATED** (trained, val-selected, locked test evaluated once). Not scientifically evaluated beyond a single seed; no CIs yet.

## 7. Next-stage prerequisites
1. A team member reviews the adjudication and source registry, fills in the source URL/version, and runs `scripts/approve_detector_data.py` with their own name. Then commit.
2. Upload `TXL-PBC_Dataset.zip` to `MyDrive/MEM/datasets/`; run the notebook with `PINNED_COMMIT` set to that commit.
3. Review the val metrics and the run manifest; only then decide on the one-time test evaluation.
4. Then: detector recall / missed-cell analysis, followed by Layer 04 patch extraction.
