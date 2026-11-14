# Layer 04 — WBC Patch Extraction and Lineage (TXL-PBC), 2026-11-14

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

Patches are cell-*type* (WBC) crops. They carry no disease, blast or malignancy label.

## 1. Changes
| File | Change |
|---|---|
| `src/mem/detection/patch_extraction.py` | `extract_from_box` returned only the record, so a patch could never be saved; new `extract_patch` returns `(image, record)`; old method kept as a wrapper. `save_patch` collision check compared a pixel hash with a file-bytes hash; now both are pixel hashes. |
| `src/mem/detection/patch_pipeline.py` | `extract_wbc_patches`: partition from the membership lock only; source image hash re-verified; exact duplicate label rows counted once; detector crops linked one-to-one (IoU ≥ 0.5) to GT WBCs or marked unmatched; test partition only with flag + logged reason. |
| `tests/unit/test_detector_training_gates.py` | 3 new pipeline tests; `test_patch_extraction.py` 16 existing tests still pass. |

## 2. Executed run
Colab T4, code commit `d3faeb0`, lock `99a254e4…`, detector `txl_yolo11s_seed42_e100/best.pt` (`3d399778…`), conf 0.25.
Patch config: 256×256, context padding 0.15, square crop then resize (no aspect distortion), reflect padding at image edges (flagged per patch).
Artifacts: `MyDrive/MEM/runs/layer04/txl_wbc_d3faeb0/{ground_truth,detector}/` (`patches.jsonl`, `summary.json`, PNGs).

| Partition | Images | GT WBC boxes | GT patches | Detector WBC patches | linked to a GT WBC | unmatched (candidate FP) |
|---|---|---|---|---|---|---|
| train | 882 | 903 | 903 | 908 | 900 | 8 |
| val | 246 | 251 | 251 | 253 | 250 | 3 |

Extraction errors: 0 in both modes. Test partition: not extracted.

Notes:
- Train detector numbers are **in-sample** (the detector was trained on these images); val is the honest comparison: 250/251 GT WBCs recovered, 3 unmatched detections.
- Unmatched detections are not confirmed false positives; they need visual review (some may be unannotated WBCs).

## 3. Lineage per patch (`patches.jsonl`)
`patch_id`, `record_id`, `split` (from lock), `split_lock_id` (= membership hash), source image path and SHA-256, `original_bbox_xyxy` (original-image pixels), expanded and square boxes, clipping/reflection flags, target size, `patch_sha256` (pixel hash), `patch_file_sha256`, QC scores, `patch_source` (`ground_truth` / `detector_prediction`), detector run id, checkpoint hash, confidence, and the matched GT box for detector crops.

## 4. Limitations
- ~1.15k WBC patches is small; TXL-PBC WBCs are not labelled by WBC subtype, so these patches serve the end-to-end (GT vs detector crop) comparison, not morphology classification.
- Image-level independence only; TXL-PBC sources overlap PBC/WBCAtt-derived data (unaudited).
- Reflect padding at edges can mirror neighbouring cells into a crop; flagged per patch.

## 5. Status
- Patch pipeline: **SYNTHETIC_VALIDATED** and **REAL_DATA_VALIDATED** (train/val).
- Morphology preservation review (montages): **NOT_STARTED**.
