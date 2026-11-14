# Model and Data Card

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

This card is unusually short because the honest answer, as of Stage 10, is that **no trained model and no real dataset exist in this repository.** A model/data card that invented details to look complete would itself be a fabrication of exactly the kind this project's audit process exists to catch (see `docs/stages/STAGE_10_REPORT.md`'s Project-Wide Integrity Summary). This document will be expanded only when the facts below actually change, with each addition traceable to a real training/data-acquisition run.

## Model

- **Architecture options implemented:** TinyCNN, ResNet-50, EfficientNet, ViT-Small (with optional Global-Local Attention pooling) — `src/mem/models/backbones.py`, `src/mem/models/wrapper.py`.
- **Trained weights:** **none.** Every backbone test in this repository uses `pretrained=False` or a tiny randomly-initialized instance (verified: no `torch`/`huggingface` weight cache directory exists in this environment; see `docs/stages/STAGE_5_REPORT.md`).
- **Training data used to produce the current weights:** none exist, so this is not applicable. No checkpoint file is tracked in git or present in the working tree (verified via `find . -iname "*.pt" -o -iname "*.ckpt"` after every stage).
- **Intended use when a real model eventually exists:** research exploration of morphology embeddings in blood-smear imagery. **Not** intended for clinical diagnosis, treatment selection, or any individual-patient decision, regardless of future validation results — see `docs/CLAIMS.md`.
- **Known architectural limitations:** the Macenko stain-normalization branch (`src/mem/preprocessing/stain.py::MacenkoNormalizer`) is an SVD-based stain-vector estimate per Macenko et al.'s method, not independently benchmarked against the reference implementation's published results (`docs/stages/STAGE_3_REPORT.md` item 2); the custom VOC-11-point AP implementation in the detector metrics module is explicitly labeled (`ap_methodology`/`is_coco_style_ap=False`) and must never be reported as COCO-style AP50:95 (`docs/KNOWN_ISSUES.md`).

## Data

- **Real datasets acquired or used for training/evaluation in this repository: none.** The contract that governed this project's Stages 0-10 explicitly prohibited downloading real datasets or model weights at every stage. See `docs/DATASETS.md` for the dataset *roles* the adapter layer is designed to support (TXL-PBC, WBCAtt/PBC, AML-Cytomorphology_LMU, C-NMC, AML-Cytomorphology_MLL_Helmholtz, ALL-IDB, TCGA/GEO) — none have been acquired, licensed, or inspected for real label formats.
- **Synthetic fixtures used throughout testing:** small in-memory PIL/numpy-generated images and vectors, explicitly labeled as synthetic in every test and in the Streamlit app's UI text. These are not derived from, and do not resemble, any real patient's data.
- **Per-dataset label mapping:** implemented as an empty-dict stub for all 9 supported dataset roles (`src/mem/data/adapters.py::load_labels()`); real label mapping requires inspecting each dataset's actual native format, which requires acquiring the dataset first — explicitly deferred, `docs/KNOWN_ISSUES.md` item 17.
- **De-identification:** not applicable, since no real patient data has been acquired. The privacy-scanning mechanism that would apply if/when real data is acquired (`mem.data.privacy.scanner`) is implemented and tested against synthetic examples only, and its own documentation (`docs/KNOWN_ISSUES.md`) states explicitly that a scan passing is not proof of de-identification.

## Disclaimer

Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
