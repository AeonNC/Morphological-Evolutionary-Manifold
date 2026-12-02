# Reproducing MEM results (Google Colab, T4)

> Research Use Only. Every step reads and writes locked, hashed artefacts. Order matters: a later step refuses to run if its inputs' hashes or lock membership differ.

Paths below assume `R=/content/drive/MyDrive/MEM/runs`, `LOCK=$R/layer02/mll23/mll23_membership_lock.json`, the MLL23 images extracted to `/content/mll23_data`, and the decode-once cache at `/content/mll23_cache`.

| Step | Layer | Command | Output |
|---|---|---|---|
| 1 | 01–02 | `python scripts/mll23_onboard.py …` (MD5 check → hashes → near-duplicates → extraction) | hashes, duplicate groups |
| 2 | 02 | `python scripts/build_folder_label_lock.py …` | sealed `MembershipLock` (needs a recorded approval) |
| 3 | 03 | `notebooks/colab_layer03_yolo_txl_pbc.ipynb` (TXL-PBC lock → YOLO → val → one-time test) | `$R/layer03/…` |
| 4 | 05–06 | `bash scripts/queue_layer06.sh $LOCK /content/mll23_data $R/layer05 /content/mll23_cache` (ResNet-50 run separately with `scripts/run_cell_classifier.py`) | `$R/layer05/<run>/` |
| 5 | 05 | `python scripts/run_linear_probe.py --run-id mll23_probe_resnet50_imagenet --lock $LOCK --cache-dir /content/mll23_cache --runs-root $R/layer05` | frozen-feature control |
| 6 | 05 | `bash scripts/queue_seeds.sh /content/mem $LOCK /content/mll23_data $R/layer05 /content/mll23_cache <wait-pid>` | seeds 43/44 |
| 7 | 07 | `python scripts/dump_val_logits.py --runs-root $R/layer05 --run-id <run> --split val --split train` then `python scripts/run_calibration.py --runs-root $R/layer05 --run-id <run> --out-root $R/layer07` | logits/embeddings, `calibration.json` |
| 8 | 07 | `python scripts/run_bootstrap_ci.py --runs-root $R/layer05 --out $R/layer07/<file>.json --run … --pair a:b` | CIs, paired differences |
| 9 | 08 | `python scripts/run_population_study.py --run-dir $R/layer05/<run> --out-root $R/layer08` (pre-registered); `scripts/run_population_study_fixed_n.py` (exploratory) | `population_study*.json`, `bags*.csv` |
| 10 | 09 | `python scripts/run_rare_cell_benchmark.py --lock $LOCK --out-root $R/layer09_v2 --features probe=… --features effb0_excl=… --features effb0=…` | `rare_cell_benchmark.json` |
| 11 | 10 | `python -c "from mem.knowledge_graph.pipeline import build_biology_kg; …"` on `configs/knowledge_graph/*.csv` (strict) | validated graph, GraphML |
| 12 | 11 | `python scripts/select_reported_model.py` (val only), then `python scripts/run_locked_test.py --run-dir … --calibration …` **once per run** | `selection.json`, `test_metrics.json`, `test_access_log.jsonl` |
| 13 | – | `python scripts/make_figures.py --runs $R --out $R/figures`; `python scripts/error_montage.py …` | PNG/PDF figures |

Steps 7–12 are chained in `scripts/finalize_pipeline.sh`. Use `scripts/runs_status.py` for a one-line status per run.

## Colab rules learned the hard way
- Start long jobs with `(setsid nohup … > log 2>&1 < /dev/null &)`. Do not start them with `subprocess.Popen` from the kernel, because a notebook interrupt kills them.
- Do not chain `cmd && setsid … &` in a cell: the cell then blocks until the job ends.
- Never check out a new commit in a clone that a running job is executing from.
- Type single-line cells only: the editor's auto-indent corrupts multi-line input.

## Known environment needs
`gudhi` (Layer 08) is installed with pip in Colab. `streamlit` is needed only for the app tests (they skip without it). Colab ships `torch`, `timm`, `torchvision`, `ultralytics` (pinned in the notebook) and `sklearn`.
