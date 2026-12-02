# Layer 12 — Smear review assistant (Research Use Only)

## Intended use
An assistant for a qualified reviewer (haematopathologist / trained technologist) looking at peripheral-blood-smear field images. It **proposes**; the reviewer **decides**. For every white cell it shows:
- the suggested class and its calibrated probability, plus the two runner-up classes;
- whether the cell is in the review queue, and the plain-language reason(s);
- the most similar labelled reference cells from the training partition (example-based explanation);
- a provisional differential that separates confident suggestions from cells still waiting for the reviewer.

The reviewer accepts or changes every queued label, and may change any confident one. Export is blocked until every queued cell has a decision, and the exported record keeps the assistant's suggestion and the reviewer's decision side by side (`reviewer_changed` lists disagreements) for audit.

Not intended for: unsupervised reporting, diagnosis, treatment decisions, MRD, or any use without a reviewer.

## Explanations (added 2026-11-17; `src/mem/app/explain.py`, tests `tests/unit/test_explain.py`)
Every cell gets a plain-language explanation built only from checkable evidence, labelled by source:
- **Track record (validation):** "On validation cells where this model suggested X with confidence in this band, it was correct in N % of M cells; when wrong, the cell was most often Y." Built by `scripts/build_track_record.py` from the run's own val outputs and val-fitted temperature; the app refuses a track record from another checkpoint. Val also chose the checkpoint and thresholds, so the rates are mildly optimistic; the locked-test summary is shown alongside. Bands with < 20 cells fall back to the class-level rate and say so.
- **This cell's model output:** calibrated probability (never printed as 1.00 or 0.00), runner-ups, how many of the 5 most similar training cells share the label, and the review reasons in plain sentences.
- **What to check under the microscope:** a morphology checklist for the suggested class and for the main alternative. It is AI-drafted reference text **pending pathologist sign-off**, not the model's reasoning.
- **Image summary:** counts, how many cells need review, cells unlike the training data, and a warning when the cell count is too small for a reliable differential.
- **Printable HTML record:** annotated field, differential, every cell's crop (exactly the crop the model classified), explanation, checklists and reviewer decision, plus test performance, limitations and full provenance.

Validation track record of the selected model (precision of each suggestion on val): basophil 0.93, eosinophil 0.99, hairy cell 0.95, lymphocyte 0.92, LGL 0.94, neoplastic lymphocyte 0.65, reactive lymphocyte 1.00 (n = 2), metamyelocyte 0.67, monocyte 0.88, myeloblast 0.97, myelocyte 0.77, band 0.69, segmented 0.98, normoblast 0.997, plasma cell 0.98, promyelocyte 0.77, atypical promyelocyte 0.997, smudge cell 0.98 (`runs/layer12/track_record_mll23_efficientnet_b0_s42.json`).

End-to-end smoke test (2026-11-17, T4, one val image per class, 18 images): all ran; every wrong or near-tied suggestion was routed to review (e.g. a neoplastic lymphocyte suggested as monocyte at 0.35; myelocyte 0.48 vs metamyelocyte 0.47), and one cell was flagged as unlike the training cells. Wiring check only, not an accuracy estimate.

## Components (code)
| Piece | File |
|---|---|
| Routing rule, differential, report, reference index (torch-free, unit-tested) | `src/mem/app/review_assistant.py` |
| Real-model pipeline (YOLO11s WBC detection → crop → classifier → temperature) | `SmearReviewPipeline` in the same file |
| Reviewer UI (Streamlit) | `src/mem/app/review_app.py`, config `configs/app/review_assistant.yaml` |
| Threshold choice on val | `scripts/review_policy_from_val.py` |
| Crop framing study on val | `scripts/crop_framing_study.py` |
| Wiring smoke test | `scripts/smoke_review_assistant.py` |

Tests: `tests/unit/test_review_assistant.py` (15 pass).

Fail-closed behaviour: missing file, checkpoint hash mismatch, non-`COMPLETED_VAL` run, detector without a unique `WBC` class, reference embeddings from another checkpoint or from a non-training partition, or a non-finite probability vector → error, never a partial result.

## Review rule (why a cell goes to the queue)
A cell is queued if any of: top-class probability below `min_top1_prob`; gap to the runner-up below `min_margin`; detector confidence below `min_det_conf`; top class in the reviewer-chosen `always_review_labels`; optionally, fewer than `min_neighbour_agreement` of the nearest reference cells share the suggested label.

### Thresholds chosen on validation (EfficientNet-B0 s42, `docs/evidence/review_policy_mll23_efficientnet_b0_s42_val.json`)
Protocol fixed before results: calibrated with the Layer 07 temperature (T = 1.230, fitted on the calib_fit half of val); thresholds chosen on the calib_fit half with target "error among confident cells ≤ 1%, and ≤ 5% for every class with ≥ 20 confident cells", fewest reviews wins; reported on the calib_eval half (n = 3,120), which was held out from both the temperature fit and the threshold choice.

Chosen: `min_top1_prob` 0.97, `min_margin` 0.0. On the held-out half:

| Measure | Value |
|---|---|
| Cells sent to review | 22.8% |
| Error among confident (auto-suggested) cells | 0.66% |
| Classifier errors that land in the review queue | 91.2% |
| Overall accuracy before review | 0.942 |

Per class, maturation stages almost all go to review (metamyelocyte 36/36, myelocyte 55/56, band 49/52, promyelocyte 43/56), which matches the known confusions (myelocyte↔promyelocyte, band↔segmented). Rare lymphocyte subtypes (neoplastic 12/13, reactive 1/2) also mostly go to review.

### Locked test (2026-11-17; policy fixed beforehand, applied once to the saved test logits)
EfficientNet-B0 s42 is the Layer 11 val-selected model, and re-tuning on val gave the same thresholds. On the locked test (n = 6,252): **22.7 % of cells sent to review, 0.54 % error among confident cells, 92.5 % of classifier errors routed to review, 0.945 accuracy before review.** The val estimates held. No threshold was changed after seeing these numbers (`runs/layer11/test_output_reuse_log.jsonl`).

Limits of these numbers: these are single-cell MLL23 images, not detector crops from smears; val also chose the checkpoint; image-level split (no patient ids); the reviewer's own accuracy is not modelled. They describe the classifier's routing, not the whole assistant on real smears.

### "Unfamiliar appearance" check (EfficientNet-B0 s42; `runs/layer12/reference_similarity_effb0_s42.json`)
For every val cell, cosine similarity (classifier embedding) to its nearest training-partition reference cell. Cut-off = 1st percentile of val similarities = **0.912**. The 63 of 6,251 val cells below it had **39.7 %** classifier error, against **5.4 %** for the rest, so low similarity does concentrate errors. In the app such cells go to review with the reason `unfamiliar_appearance`. Untested on genuinely new appearances (other stain, scanner or magnification), which is where it would matter most.

## Wiring smoke test (2026-11-15, CPU, 5 MLL23 val images)
All five images: detector found exactly one WBC; classifier, temperature and routing ran; reports written. All five went to review, and two were misclassified on the detector crop (true lymphocyte → promyelocyte 0.79; true atypical promyelocyte → promyelocyte 0.42), whereas the same model classifies native val images at 0.943 accuracy. Most likely cause: the crop (box + 15% margin) frames the cell much tighter than the training images do. The crop framing study (`scripts/crop_framing_study.py`) measured this on a class-balanced val sample.

### Crop framing study v1 (345 MLL23 val images, 20 per class where available; output `MyDrive/MEM/runs/layer12/crop_framing_study_effb0_s42.json`)
- Detector found exactly one WBC in 85.8 % of images, none in 0.3 % (the rest: extra partial cells at the edge; the most confident box is used).
- The WBC box spans a median **0.60** of the MLL23 image side, which is how training images frame a cell.
- Balanced accuracy by crop margin (half A, used to choose) and held-out half B:

| Crop | Half A | Half B |
|---|---|---|
| box + 15 % (initial setting) | 0.629 | **0.594** |
| box + 50 % | 0.818 | — |
| box + 100 % | 0.886 | — |
| box + 150 % (chosen on A) | 0.892 | 0.811 |
| native image (training framing) | 0.892 | 0.800 |

The initial tight crop cost about 0.2 balanced accuracy. Caveat: on these single-cell images, margins ≥ 1.0 mostly hit the image edge and become "the whole image", so the chosen 1.5 is not a framing that can be transferred to smears. v2 measures clipping per margin and the margin matched to the training framing (≈ 1/0.60 − 1 ≈ 0.67).

### Crop framing study v2 (same 345 images; `crop_framing_study_effb0_s42_v2.json`)
| Margin | Half-A balanced accuracy | Crops cut by the image edge |
|---|---|---|
| 0.15 | 0.629 | 13 % |
| 0.40 | 0.791 | 34 % |
| 0.50 | 0.818 | 46 % |
| 0.60 | 0.840 | 60 % |
| **0.67 (training-framing match)** | **0.853** | 68 % |
| 0.80 | 0.881 | 81 % |
| 1.00 | 0.886 | 92 % |
| 1.50 | 0.892 | 100 % |
| native image | 0.892 | — |

Accuracy rises with margin, but so does clipping, so on single-cell images the two cannot be separated: larger margins look better partly because they turn into the native image. **Decision:** the app uses margin **0.67**, the value that reproduces the training framing (measured, not tuned to accuracy). It is not validated on smear fields; that needs smears with WBC-subtype labels (open item 1 below).

### Smoke test after the framing fix (same 5 images; margin 0.67; 5 nearest training reference cells)
| True class | Suggestion | Routed | Nearest reference labels |
|---|---|---|---|
| basophil | basophil 1.00 | confident | 5/5 basophil |
| lymphocyte | monocyte 0.40 | review (low confidence, close alternative) | 4/5 lymphocyte |
| myeloblast | myeloblast 0.74 | review (low confidence; always-review class) | 2/5 myeloblast, 3/5 smudge cell |
| neutrophil_segmented | neutrophil_segmented 1.00 | confident | 5/5 segmented |
| promyelocyte_atypical | promyelocyte_atypical 1.00 | review (always-review class) | 5/5 atypical promyelocyte |

Five images show the pieces work together; they are not an accuracy estimate. The lymphocyte case shows the intended behaviour: a wrong low-confidence suggestion is queued, and the reference cells point the reviewer to the likely answer.

## What is still needed before anyone relies on it
1. Joint detector→classifier evaluation on smear fields with expert WBC labels (TXL-PBC has WBC boxes but no WBC subtypes, so this needs a dataset with both, or local expert annotation).
2. Re-run threshold selection for the Layer 11 val-selected model, once selection exists.
3. Choose `min_neighbour_agreement` on val (currently 0 = off).
4. A reader study: reviewer time and accuracy with vs without the assistant, on held-out data.
5. Local validation on the target lab's scanner/stain, and regulatory review before any clinical use (e.g. CDSCO medical-device software rules in India). None of this is done.
