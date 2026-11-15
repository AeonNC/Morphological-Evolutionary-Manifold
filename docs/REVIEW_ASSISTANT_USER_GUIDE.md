# Smear review assistant: user guide (Research Use Only)

**What it is:** a second pair of eyes that pre-sorts white cells so a qualified reviewer spends time where it matters. It never signs out a result. Every label is a suggestion until the reviewer accepts or changes it.

## Running it (Colab, research setting)
```bash
git clone -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_app
cd /content/mem_app
pip install ultralytics==8.4.175 streamlit pyyaml
# Drive must be mounted (models and calibration live in MyDrive/MEM/runs)
streamlit run src/mem/app/review_app.py -- --config configs/app/review_assistant.yaml
```
Only de-identified images. Do not upload patient images to personal Colab/Drive; institutional data needs institutional approval and an approved compute environment.

## What you see for each image
1. **Annotated field:** green boxes are confident suggestions, amber boxes are in your review queue.
2. **Review queue,** lowest confidence first. For each cell:
   - the crop, the suggested class and its calibrated probability;
   - the two runner-up classes ("alt: …");
   - **Why review:** plain reasons, for example `close_alternative: promyelocyte at 0.41 vs myelocyte at 0.52`, `always_review_class: myeloblast is always shown to the reviewer`, or `unfamiliar_appearance: closest reference cell similarity 0.88 < 0.91` (the cell looks unlike the training cells; on val such cells were wrong about 40 % of the time);
   - **Most similar reference cells:** the closest labelled cells from the training set, with thumbnails ("looks most like these confirmed cells");
   - **Your call:** pick the class, "not a WBC / artefact" or "cannot classify".
3. **Confident suggestions:** collapsed by default; you can open and change any of them.
4. **Provisional differential:** confident vs waiting-for-review counts per class.
5. **Reviewer-confirmed differential and export:** available only after every queued cell has your decision. The JSON record keeps the assistant's suggestion and your decision for each cell, lists where you disagreed, and records the model hashes, calibration temperature and review thresholds.

## How much it saves, and how sure we are
On held-out MLL23 single-cell validation images (EfficientNet-B0, thresholds chosen on the other half): 77 % of cells were confident suggestions with 0.66 % error, 23 % went to review, and 91 % of the classifier's mistakes were in the review queue. This is **not yet measured on whole smears**: detector-to-classifier performance on smears, reviewer time saved and reviewer accuracy with the tool all still need a proper study (see `docs/stages/LAYER_12_REVIEW_ASSISTANT.md`).

## Known weak spots
- Maturation stages (myelocyte, metamyelocyte, promyelocyte, band) are hard for the model: nearly all of them go to review, by design.
- Rare classes with few training cells (reactive and neoplastic lymphocytes) are unreliable.
- A new scanner, stain or magnification can shift everything; validate locally first.
- Probabilities and neighbours are model outputs, not biological evidence.
