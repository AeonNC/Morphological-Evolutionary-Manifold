# HANDOFF — 2026-12-02 19:30 IST — ALL GPU WORK COMPLETE

- Tasks 1–5 and 8a of the 2026-11-27 plan are done; every run has val_metrics.json + best checkpoint on Drive.
  - ViT seeds: ViT-S 0.808 ± 0.022, ViT-S+GLA 0.841 ± 0.021; selection unchanged; GLA effect inconclusive; fixed-seed rerun noise up to 0.039 (`docs/evidence/vit_seed_results.md`).
  - HED-light augmentation: no detectable effect (`docs/evidence/final_gpu_results.md`).
  - Layer 14 C-NMC leakage CV: grouped 0.811 ± 0.145 vs leaky 0.942 ± 0.013; +0.132 below the pre-registered 0.291 threshold → "not detected at this size"; exploratory pattern reported.
  - Full suite at 8ddf2c8: 764 passed, 4 skipped, 0 failed.
- Remaining (no GPU): release tag `v1.1-research` on `phase1-2-rebuild` (create in the GitHub web UI; use the branch name as target, not a short SHA); repo back to private (Nikhil). Paper writing only when asked.
- Needs people (unchanged): pathologist sign-off, ethics approval, independent cohort.

---
# HANDOFF — 2026-11-29 13:40 UTC (19:10 IST) — session ended (free GPU quota used up)

- **Done and recorded:** ViT seeds 43/44 val numbers (`docs/evidence/vit_seed_results.md`; artefacts of 3 runs lost in the 27 Nov Drive-sync failure).
- **Possibly done:** HED-light aug s42 (finished cleanly 11:55 UTC; Drive copy unverified).
- **Not done:** aug s43/s44, all 10 Layer 14 C-NMC runs, summary, final test suite, ViT reruns (artefacts only). See DECISIONS 2026-11-29 (two incidents).
- **Next session (fresh T4):** repo public for the session → T4 → mount Drive → `!mv /content/mem /content/mem_notebook_copy` if a notebook cell cloned it → ONE cell, run ONCE:
  `!git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_final && setsid nohup bash /content/mem_final/scripts/queue_resume_gpu.sh <head sha> > /content/resume_gpu.log 2>&1 < /dev/null &`
  Monitor only with `!tail -n 8 /content/resume_gpu.log`. Expected: ~30 min setup, ~1.5 h tasks 4–5 + tests (`TASKS_4_5_DONE`), then ~85 min ViT reruns. Keep the tab active (re-run the monitor every 20–30 min).
- After: verify on Drive (web UI) that `val_metrics.json` files exist; then results docs, release tag; repo back to private.

---
# HANDOFF — 2026-11-27 18:40 UTC (00:10 IST)

- Repo temporarily public for this Colab session (Nikhil); make private again at session end.
- **Done:** ViT-S / ViT-S+GLA seeds 43/44 (task 1–3). Val means: EffNet-B0 0.846 ± 0.016, ResNet-50 0.832 ± 0.032, ViT-S 0.821 ± 0.028, ViT-S+GLA 0.819 ± 0.027. Selection unchanged; the seed-42 GLA gain (+0.056) did not replicate and is withdrawn. `docs/evidence/vit_seed_results.md`.
- **Running (Colab T4, log `/content/final_gpu.log`, queue `scripts/queue_final_gpu.sh cc5b690`):** task 4 HED-light augmentation arm (3 seeds) → task 5 Layer 14 C-NMC leakage CV (10 runs) → full test suite. Pre-registered DECISIONS 2026-11-27. Rerun the same command on a fresh T4 to resume (finished runs skipped).
- Then (CPU): results docs for tasks 4–5, release tag.

---
# HANDOFF — 2026-11-21 08:00 UTC (13:30 IST)

- Conference audit E2/E3 done on Colab CPU (pre-registered DECISIONS 2026-11-21 06:50 UTC). E2: interior 0.969, background 0.938; E3: Reinhard/Macenko do not remove separability (all ≥ 0.98). `docs/evidence/conf_e2e3_results.md`.
- Colab: two cells were added at the top of `colab_layer03_yolo_txl_pbc.ipynb` (session copy, run cell + log check); no YOLO cell was run.
- ViT seeds 43/44 (GPU) still pending.

---
# HANDOFF — 2026-11-21 (IST night)

- MLL-Helmholtz: owner permission by email recorded in the registry (terms still to be transcribed by Nikhil). Peer-review licence blocker resolved.
- **Next GPU job (pre-registered, DECISIONS 2026-11-21): ViT-S and ViT-S+GLA seeds 43/44**, ~1.7 T4 GPU-h + ~30 min MLL23 download/cache. Val only; selection and locked test not revisited.
- Colab steps (fresh T4):
  1. Colab Secrets (key icon): add `GH_TOKEN` = fine-grained token, read-only *Contents*, this repo only; enable notebook access.
  2. Cell: `from google.colab import drive; drive.mount('/content/drive')` (a person approves).
  3. Cell:
     ```
     import os, subprocess; from google.colab import userdata
     os.environ['GH_TOKEN'] = userdata.get('GH_TOKEN')
     t = os.environ['GH_TOKEN']
     subprocess.run(['git','clone','-q','-b','phase1-2-rebuild',f'https://x-access-token:{t}@github.com/AeonNC/Morphological-Evolutionary-Manifold.git','/content/mem_cur'], check=True)
     subprocess.run(['git','-C','/content/mem_cur','remote','set-url','origin','https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git'], check=True)
     !setsid nohup bash /content/mem_cur/scripts/queue_vit_seeds.sh > /content/vit_seeds.log 2>&1 < /dev/null &
     ```
  4. Follow: `!tail -n 20 /content/vit_seeds.log`. Never interrupt the launching cell. Done when the log shows `VIT_SEEDS_DONE`; `runs/layer05/seed_table_val.json` is on Drive.
- After: report the seed table in RESULTS_SUMMARY / PAPER_DRAFT §3; Layer 08 extras on the new embeddings are optional and not planned.

---
# HANDOFF — 2026-11-19 16:40 UTC (22:10 IST)

- **Repository is PRIVATE** (guide's instruction, 19 Nov). 0 forks. Do not make it public, share links, or publish releases publicly without the guide's approval.
- Consequence for Colab: `git clone https://github.com/AeonNC/...` in notebooks/queue scripts now fails without credentials. Next Colab session: store a fine-grained GitHub token (read-only, this repo only) in Colab Secrets as `GH_TOKEN` and clone with `https://x-access-token:$GH_TOKEN@github.com/AeonNC/Morphological-Evolutionary-Manifold.git`. Never print the token or write it to Drive/logs.

---
# HANDOFF — 2026-11-19 13:45 UTC (19:15 IST)

- **13A negative control (pre-registered) done:** image statistics alone separate the 13A cohorts (patient CV AUROC 0.990 ± 0.003; focus 0.876, border colour 0.75–0.81; image size identical). The 13A morphology interpretation is weakened; source unresolved (acquisition vs non-leukaemic blood differences). `docs/evidence/layer13_negative_control.md`; results, paper, app FLAG_STATUS updated.
- Release `v1.0-research` published on GitHub at 89fa96f (a first attempt landed on stale `main` 80a6a74 and was deleted and recreated). Note: default branch `main` is 107 commits behind `phase1-2-rebuild`.
- Secondary metrics done (`docs/evidence/secondary_metrics.md`): ≥30-class balanced accuracy test 0.894; 13B weighted F1 0.818.
- Next GPU session (tomorrow's quota): ViT-S and ViT-S+GLA seeds 43/44 (approved), ~1.7 T4 GPU-h.

---
# HANDOFF — 2026-11-19 11:20 UTC (16:50 IST)

- Stain-normalisation ablation **complete, 3 seeds per arm** (Colab T4, 10:14–11:17 UTC): no detectable effect for Reinhard or Macenko (all same-seed differences inside the 0.028 seed range). `docs/evidence/stain_ablation_results.md`, paper §3.9 updated. GPU work for the pre-registered plan is finished.
- Drive: cut run from 18 Nov renamed `layer06_stain/zz_cut_mll23_efficientnet_b0_s43_stain_reinhard` (excluded).
- MTDI decided (approved 18:20 IST): components only, no composite; legacy app.py no longer shows "MDI total".
- Mock peer review written: `docs/PEER_REVIEW_SIMULATION.md` (verdict: major revision; licence blocker; action list of 12 items).
- Full suite on Colab CPU at c134b18: 758 passed, 3 skipped, 0 failed (Drive `runs/final_test_suite_c134b18.txt`). `requires-python` fixed (KNOWN_ISSUES 2026-11-19).
- Open: release tag; review action items need team decisions. Needs a person: MLL-Helmholtz licence (TCIA), pathologist sign-off, ethics approval, independent cohort.

---
# HANDOFF — 2026-11-18 17:20 UTC (22:50 IST)

- Done tonight on Colab T4: full suite 757 passed / 4 skipped; stain ablation Reinhard s42 (val 0.850 vs raw 0.856: no detectable effect), `docs/evidence/stain_ablation_results.md`.
- Next GPU session: fresh T4 → mount Drive → `git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_cur && touch /content/suite_done && setsid nohup bash /content/mem_cur/scripts/queue_stain_ablation.sh > /content/stain.log 2>&1 &` (downloads MLL23 ~25 min, builds caches, skips finished arms on Drive; Macenko s42 next, then seeds 43/44).
- Needs a person: MLL-Helmholtz licence (TCIA), pathologist sign-off, ethics approval.

---
# HANDOFF — 2026-11-18 16:30 UTC (22:00 IST)

Research Use Only. Branch `phase1-2-rebuild`.

## Done this session (CPU only; no GPU needed)
- Layer 13 results collected from Drive and reported against the pre-registered protocol: `docs/evidence/layer13_results.md` (raw JSONs + SHA256SUMS in `docs/evidence/layer13/`).
  - 13A: suspicious-cell fraction AUROC 1.00 (92 patients, narrow margin); the any-single-cell app rule is **refuted** (specificity 0.12).
  - 13B: C-NMC patient AUROC 0.954 [0.866, 1.00]; model biased towards ALL (specificity 6/14 at 0.5); val temperature worsened test calibration.
- Exploratory follow-ups P1–P4 (specified before computing): `scripts/layer13_posthoc.py`.
- App: case flag replaced by the fraction rule (≥ 10.4 % of ≥ 25 cells; new states `insufficient_cells`, `isolated_findings`), plus a note that cell-type names are categories, not findings. Tests updated/added.
- Erratum fixed in code: locked-test note no longer says "MLL23" for other datasets.
- Governance gap recorded and corrected: registry entries for MLL-Helmholtz (licence UNKNOWN) and C-NMC (CC BY 3.0, archived page).
- RESULTS_SUMMARY, PAPER_DRAFT (2.9, 3.8, discussion 7–8, limitations, abstract), stage report updated.
- Tests in this workspace (no torch/gudhi/typer): 574 passed; the 17 failures and 2 collection errors are the same before and after the change (missing packages). **Full suite still needs a Colab run.**

## Needs a person
1. Read the MLL-Helmholtz licence on the TCIA page (DOI 10.7937/6PPE-4020) and record it in `configs/data/source_registry/mll_helmholtz.json`.
2. Pathologist sign-off (checklist, KG edges, and now the case-flag wording); ethics approval; an independent cohort with hard negatives (MDS, reactive) to validate the case flag.

## Next (Colab, when available)
`git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_t && cd /content/mem_t && pip -q install -e . gudhi typer && python -m pytest -q` (last full run 8a73219: 713 passed). Then contract §4 per-run artifacts and §7 CPU end-to-end interface test; stain-normalization ablation; MTDI formula decision; mock peer review.

---
# HANDOFF — STOP POINT (2026-11-17 19:25 UTC / 2026-11-18 00:55 IST)

Research Use Only. Stopped by Nikhil for the night; resume tomorrow.

## Left running on Colab (may finish or be cut by the free GPU quota; outputs go to Drive)
- 13A AML vs control rerun (fixed commit 1598446): `/content/mem_l13a`, log `/content/l13a.log` → `MyDrive/MEM/runs/layer13_aml/` (`cell_probs.npz` is saved before metrics; a rerun reuses it).
- 13B C-NMC training from `scripts/queue_layer13.sh`: log `/content/l13.log` → `runs/layer05/cnmc_efficientnet_b0_s42`, lock `runs/layer13_cnmc/cnmc_patient_lock.json` (34/8/31 patients, 188 cross-patient duplicate images excluded).

## Resume tomorrow (fresh runtime)
1. Runtime → T4; Nikhil mounts Drive.
2. `!git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_post && cd /content/mem_post && mkdir -p /content/l13_zips && ln -sf "/content/drive/MyDrive/PKG - AML-Cytomorphology_MLL_Helmholtz_v1.zip" /content/l13_zips/helm.zip && ln -sf "/content/drive/MyDrive/PKG - C-NMC 2019.zip" /content/l13_zips/cnmc.zip`
3. Also needs MLL23 at `/content/mll23_data` for the 13A overlap audit and the app: run the MLL23 download part of `scripts/colab_resume.sh` (Zenodo, MD5-checked), and `pip install ultralytics==8.4.175 gudhi`.
4. `bash scripts/queue_layer13.sh /content/mem_post /content/drive/MyDrive/MEM/runs /content/l13_zips` (skips finished outputs; 13A reuses `cell_probs.npz`; if `runs/layer05/cnmc_efficientnet_b0_s42` exists without `val_metrics.json`, rename it `zz_cut_*` first and retrain).
5. Report 13A/13B against the pre-registered protocol (DECISIONS 2026-11-17 19:00 UTC); update the app flag status, RESULTS_SUMMARY, PAPER_DRAFT, stage report.

## Then
Contract §4 per-run artifacts and §7 CPU end-to-end interface test; full suite on Colab; stain-normalization ablation (objective 1); decide MTDI formula or drop; mock peer review. Stage report: `docs/stages/LAYER_12_13_STAGE_REPORT.md`.

---
# HANDOFF (updated 2026-11-17 19:20 UTC)

Research Use Only.

## Current stage
Layer 12 interface aligned to the "Output expectations" contract; Layer 13 patient-level validation running. Full stage report: `docs/stages/LAYER_12_13_STAGE_REPORT.md`.

## Running
`scripts/queue_layer13.sh` on Colab (log `/content/l13.log`): 13A AML vs control on MLL-Helmholtz (control + RUNX1::RUNX1T1) started 19:10 UTC; 13B C-NMC queued. Data: `MyDrive/PKG - AML-Cytomorphology_MLL_Helmholtz_v1.zip`, `MyDrive/PKG - C-NMC 2019.zip` (copies also in `MyDrive/MEM/Datasets/`). Protocol pre-registered in `docs/DECISIONS.md` (2026-11-17 19:00 UTC). Colab free quota nearly exhausted; 13B may need the next session (re-run the queue; finished steps are skipped; the test refuses a second access).

## Next bounded tasks
1. Report Layer 13 against the protocol; update the flag status, RESULTS_SUMMARY and PAPER_DRAFT.
2. Contract §4: save per-run artifacts (config, environment, embeddings + index, inventory, integrity check). §7: CPU synthetic end-to-end interface test.
3. Re-run the full suite on Colab (last full run: 8a73219, 713 passed).
4. Open, needs people/data: pathologist sign-off of the checklist and KG edges; ethics approval; labelled smears; ALL-IDB provenance (zips present in Drive; not used until official access is confirmed).

---
## Previous: HANDOFF (2026-11-17 18:20 UTC)

Research Use Only.

## State: compute-dependent work complete
- Seeds 42/43/44 for EfficientNet-B0 and ResNet-50 done; val-only selection recorded (`runs/layer11/selection.json`: **EfficientNet-B0**); one-time locked test done for every seed-42 ladder run (test access logged); review assistant re-tuned on val for the selected model (identical thresholds) and evaluated once on the saved test logits. Summary: `docs/evidence/final_results_layer11.md`, `docs/RESULTS_SUMMARY.md`, `docs/PAPER_DRAFT.md` (no [PENDING] left).
- Layer 09 v2 (target-excluded features) done: `runs/layer09_v2/`.
- Layer 08 on extra embeddings: running at hand-off (CPU, `/content/after_finalize.log`); results only extend an exploratory analysis.
- Full test suite on Colab T4 (commit 8a73219): 713 passed, 4 skipped, 0 failed (after fixing two float32-tolerance tests; KNOWN_ISSUES 2026-11-17).

## Open (needs data or people, not compute)
1. Whole-smear evaluation of the review assistant against reviewer-labelled smears (WBC-subtype labels on smear fields).
2. A second, partition-isolated dataset for external validation (C-NMC upload; MLL-Helmholtz incomplete).
3. Reader study: 2–3 reviewers, with vs without the assistant (time, accuracy). Needs ethics approval.
4. Human review of the AI-made decisions in `docs/DECISIONS.md` (standing delegation).

## Rules in force
The test partition has now been read once for each seed-42 ladder run and must not be read again; any new model needs a new test set. One GPU job at a time. Drive OAuth only by a person.

---
## Previous handoff (historical)
# HANDOFF (2026-11-15 15:00 UTC)

## State
- Branch `phase1-2-rebuild`. Layers 00–10 done with real numbers (see `docs/RESULTS_SUMMARY.md`). Layer 12 review assistant built and smoke-tested (`docs/stages/LAYER_12_REVIEW_ASSISTANT.md`, user guide `docs/REVIEW_ASSISTANT_USER_GUIDE.md`).
- Ladder CIs complete (`MyDrive/MEM/runs/layer07/bootstrap_ci_ladder.json`); all 5 ladder runs calibrated.
- Seeds: EfficientNet-B0 s43 done. ResNet-50 s43 (partial run renamed `zz_quota_…`), EfficientNet-B0 s44 and ResNet-50 s44 not run: Colab GPU quota exhausted 2026-11-15 08:32 UTC.
- Not started (needs GPU): target-excluded EfficientNet + Layer 09 v2; Layer 11 selection and the one-time locked test.
- Running on a CPU runtime at hand-off: Layer 08 on extra embeddings (`/content/cpu_post.log`); anything unfinished is redone by the GPU queue (all steps skip finished outputs).

## Next steps (in order)
1. Fresh GPU runtime → Nikhil mounts Drive → `git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_resume && bash /content/mem_resume/scripts/colab_resume.sh` (seeds → Layer 09 v2 → Layer 08 more → finalize: selection on val, then locked test once per seed-42 ladder run).
2. Record seed table (mean ± sd), selection, test metrics in the reports.
3. Point `configs/app/review_assistant.yaml` at the selected model; rerun `scripts/review_policy_from_val.py` and `scripts/reference_similarity_threshold.py` for it.
4. Open: smear-level evaluation of the assistant (needs smears with WBC-subtype labels); second dataset for external validation.

## Rules in force
Test partition read once, logged, after val-only selection. One GPU job at a time. Never interrupt job-launching cells. Drive OAuth only by a person.

---
## Previous handoff (historical)
# HANDOFF — 2026-11-15 07:45 UTC
Resumed on a fresh T4 (VM up since 06:57 UTC). A cache race (see DECISIONS 2026-11-15) cost the first seed attempts. They are preserved as `zz_*` folders in layer05 and excluded from all results.
**Running now:** `scripts/rebuild_cache_and_requeue.sh` (setsid; log `/content/requeue.log`). It rebuilds the caches in a single process, then gates on a reproduction check (EffNet-B0 s42 must reproduce its val accuracy exactly), then runs sequentially: seeds 43/44 → target-excluded run + Layer 09 v2 → Layer 08 more → finalize (calibration, CIs, val-only selection, one-time locked test).

---

# HANDOFF — STOP POINT (2026-11-14 ~11:00 UTC / 16:30 IST)

**Colab free GPU quota exhausted at ~10:59 UTC; the VM was recycled.** Decision (Nikhil, in chat): wait for the quota reset, then resume.

**Done and on Drive:** all five seed-42 ladder runs (ResNet-50, EfficientNet-B0, ViT-S, ViT-S+GLA, ViT-S+GLA+SupCon), frozen-feature probe, dumps/calibration/CIs for four of them, Layer 08 (EffNet-B0, ResNet-50, both fixed-n), Layer 09 v1 + Deep SVDD, figures. No classifier test access has happened yet.

**Not done (needs GPU):** seeds 43/44 (EffNet-B0, ResNet-50); target-excluded EffNet-B0 → Layer 09 v2; SupCon dump/calibration; ladder CIs; val-only selection; one-time locked test (pre-registered rule in DECISIONS.md).

**Resume (fresh VM, ~15 min setup + ~3 GPU-h):**
1. Runtime → T4 GPU. Cell: `from google.colab import drive; drive.mount('/content/drive')` (a person must approve the popup).
2. Cell: `!git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_resume && bash /content/mem_resume/scripts/colab_resume.sh`
3. Follow `/content/resume_queue.log`. Every job runs under setsid; do not use `subprocess.Popen` from the kernel.

---

(Earlier state, superseded:)

# HANDOFF — current state (2026-11-14 ~10:05 UTC)

**Results so far:** `docs/RESULTS_SUMMARY.md` (all layers, validation-stage, real numbers only).

**Running in Colab (T4), chained, all outputs persisted to MyDrive/MEM/runs/):**
1. Ablation ladder (`/content/mem` frozen at `39199d4`): ViT-S+GLA done; **SupCon restarted 10:20 UTC** after an interrupt killed the first attempt (see DECISIONS incident). Queue pid 75604, log `/content/l6_queue_r2.log`.
2. Seed runs (pid 67576, `scripts/queue_seeds.sh`): EfficientNet-B0 and ResNet-50, seeds 43/44, same frozen code. Log `/content/seeds.log`.
3. Layer 09 target-excluded EfficientNet-B0 (`/content/mem_l9x` at `ee65e13`, pid 68275) → dump → rare-cell benchmark v2 (`runs/layer09_v2/`). Log `/content/l9x.log`.
4. Finalizer (`/content/mem_final` at `629ad07`, pid 75635 (waits on 68275 and 67576), `scripts/finalize_pipeline.sh`): dump + calibrate every finished run → ladder bootstrap CIs → **val-only model selection** (`runs/layer11/selection.json`) → **one-time locked test** for every seed-42 ladder run (`test_metrics.json`, `test_access_log.jsonl`). Log `/content/finalize.log`.

5. Layer 08 on more embeddings (`/content/mem_l8` at `7e053c2`, pid 75232, `queue_layer08_more.sh`), after the seed runs. Log `/content/l8_more.log`.

**If Colab disconnects:** finished runs are on Drive. Re-mount Drive, rebuild `/content/mll23_cache` (`scripts/mll23_onboard.py`), re-run the unfinished queue steps. `queue_*.sh` skip runs that already have `val_metrics.json`. The finalizer is idempotent except for test evaluation, which refuses a second access by design.

**Pre-registered rules:** `docs/DECISIONS.md` (Layer 11 test access, model selection); `docs/stages/LAYER_08_PLAN.md`, `LAYER_09_PLAN.md`.

---

# MEM Handoff

> **Current (2026-11-14), branch `phase1-2-rebuild`:**
> - Adapters rebuilt (SYNTHETIC_VALIDATED; layout-checked on real archives): `docs/stages/PHASE_1_2_REBUILD_REPORT.md`.
> - Layer 03 (TXL-PBC detector): lock sealed (train 882 / val 246 / test 125 / excluded 7 near-duplicates), training harness + Colab notebook ready: `docs/stages/LAYER_03_DETECTOR_REPORT.md`.
> - Blockers: human approval of the TXL-PBC lock + source registry; no GPU run yet. MLL-Helmholtz download incomplete.
> - Next bounded task: approve (human), run `notebooks/colab_layer03_yolo_txl_pbc.ipynb` on a T4, review val metrics.
> The Stage 10 handoff below is kept for history; its test counts were not reproduced in this checkout.


> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## This is the FINAL handoff. Stage 10 (the last stage of the Shared Project Contract) is complete. There is no Stage 11.

## Checked-out state

- Repository: https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git
- Commit at checkout: `ba27461` ("New changes"), branch `main`.
- Working tree: **dirty with unstaged Stage 0 through Stage 10 changes.** Nothing has been committed or pushed, at any point across the whole project. Run `git status --short` for the live list. As of this handoff, beyond what Stage 9's handoff already listed:
  - Modified: `src/mem/app/app.py` (full rewrite — removed the hardcoded `"MCDS Score": "0.642"` display, the project's 8th shadow-coverage/fabrication incident; wired 7 pages to real Stage 1-9 modules; added the safe-upload path with PHI scanning + real `SafeImageDecoder` validation; added the persistent disclaimer banner and scope footer).
  - New: `tests/unit/test_stage10_app.py` (13 tests), `docs/stages/STAGE_10_REPORT.md`, `docs/AI_ASSISTANCE_DISCLOSURE.md`, `docs/INCIDENT_RECOVERY.md`, `docs/MODEL_DATA_CARD.md`.
  - No file under `detection/`, `preprocessing/`, `representation/`, `training/`, `topology/`, `anomaly/`, or `knowledge_graph/` was touched this stage — the application layer calls into those modules, it does not modify them.
- **Environment change:** none. All dependencies this stage's code imports (`streamlit 1.67.0`, `pandas`, `numpy`, `PIL`) were already installed from prior stages.

## Active stage

**None — the project's Stage 0-10 contract is complete.** Stage 10 finished per its own stop condition ("Stop after final release report and handoff"). Any further work (real dataset acquisition, human review, a project-scoped venv, the dead-code cleanup pass, UI expansion) is listed under "Next bounded task" below as genuinely open, human-directed follow-on work — not a Stage 11, which the contract does not define.

## Files changed (this stage)

See `docs/stages/STAGE_10_REPORT.md` section 2 for the full table. Summary: confirmed and independently re-verified a substantial `app.py` rewrite (made by an earlier attempt at this stage that was interrupted mid-work by a transient infrastructure error, not a code defect) that removed the hardcoded MCDS score and wired the app to 7 real pipeline modules with disabled-and-labeled stubs for anything unvalidated; added a new test file proving the app's underlying computations genuinely execute (topology/persistence, Deep SVDD fit+predict, KG validation, the real upload-failure path) rather than trusting that the code "looks right"; found one new, real limitation in the PHI filename scanner while doing so; and wrote the final release-status matrix and a consolidated project-wide list of all 8 shadow-coverage/fabrication incidents found across the entire project.

## Commands actually run (this stage)

Full exact sequence is in `docs/stages/STAGE_10_REPORT.md` section 3. Headline commands:

```
git log --oneline -3; git status --short                          # confirmed Stage 9 baseline + partial interrupted app.py rewrite, 81 dirty files
PYTHONPATH=src python -m pytest -q                                  # 607 passed, 2 skipped, 0 failed (baseline held)
grep -rn "0.642" src/mem/app/app.py src/ scripts/                    # confirmed the fabricated string is gone, nowhere else either
PYTHONPATH=src python -c "...app._generate_demo_embeddings(...); TopologyAnalyzer(...).compute_persistence(...); compute_morphological_diversity_index(...)..."   # real, executed, input-dependent output
PYTHONPATH=src python -c "...SafeImageDecoder().decode(corrupt_png)..."          # real failure path: valid=False
PYTHONPATH=src python -c "...AnomalyDetector(...).fit(...).predict(...)..."      # real Deep SVDD: outlier mean 10.50 vs normal mean 0.046
PYTHONPATH=src python -c "...build_fictional_fixture_graph().validate()..."      # 8 nodes, 5 edges, zero problems
# wrote tests/unit/test_stage10_app.py
PYTHONPATH=src python -m pytest tests/unit/test_stage10_app.py -q    # 1 failed (wrong PHI-pattern assumption), 12 passed
PYTHONPATH=src python -c "...scan_text_for_phi; PHI_PATTERNS inspection..."       # found the real regex, found a genuinely-matching example
PYTHONPATH=src python -m pytest tests/unit/test_stage10_app.py -q    # 13 passed, 0 failed
PYTHONPATH=src python -m pytest -q                                   # final: 620 passed, 2 skipped, 0 failed, 0 collection errors
```

## Test results and reasons for skips/not-executed

- **Final full suite, entire project: 620 passed, 2 skipped, 0 failed, 0 collection errors.** (Stage 9 baseline was 607/2/0/0.)
- **+13 new tests**, all passing, in `tests/unit/test_stage10_app.py`.
- **2 skips**, unchanged since Stage 5, both legitimate and unrelated.
- **Streamlit was not launched as a running server; no screenshot exists.** This environment has no attached interactive display. The real-computation demonstration in `STAGE_10_REPORT.md` section 3 was performed via direct Python calls to the app's own functions — documented explicitly as a substitute for a live UI screenshot, per the contract's own instruction for exactly this situation.
- **No real dataset, checkpoint, or weight file was used anywhere in this stage.**

## Remaining blockers

**None blocking "the contract" — it is complete.** Remaining items are genuinely open follow-on work, not blockers to finishing Stage 10 (full detail in `KNOWN_ISSUES.md` #78-84 and `docs/stages/STAGE_10_REPORT.md` section 10):

1. **No human has reviewed any stage's work line-by-line.** `docs/AI_ASSISTANCE_DISCLOSURE.md`'s author-review checklist is unchecked. This is the single highest-priority next step before anything in this repository is cited anywhere.
2. No project-scoped virtualenv exists; everything was run against the ambient, untested Python 3.13.13.
3. No real dataset has been acquired for any of the 9 supported roles; per-dataset label mapping (`KNOWN_ISSUES.md` #17) remains a stub.
4. `src/mem/reporting/claim_linter.py` (dead duplicate), `scripts/run_smoke_test.py` (multiple broken call sites + a pre-existing Windows-console Unicode bug), `requirements_current.txt`, and tracked `src/mem.egg-info/` all still need an explicit, separately-authorized cleanup pass.
5. `mem.cli`'s training/evaluation/extraction commands remain intentional fail-closed stubs across every stage — none are wired to the now-fully-implemented underlying modules.
6. Only 7 of the contract's full preferred application page list were built (`KNOWN_ISSUES.md` #81) — a dataset browser, embedding explorer, population-descriptor display, and detector-box/crop-provenance view are not yet in the UI.
7. Of the 7 pre-specified core comparisons in the experiment registry, 4 remain honestly `NOT_STARTED` (require real backbone/trainer runs never performed, per the contract's no-real-training constraint).

## Next bounded task

**There is no next contract stage.** The genuinely next steps, for a human continuing this project, in priority order, are listed in `docs/stages/STAGE_10_REPORT.md` section 10: (1) human review per the disclosure checklist, (2) a pinned project venv, (3) real, institutionally-authorized dataset acquisition, (4) the consolidated dead-code cleanup pass, (5) UI expansion to the full preferred page list. None of these are this AI-driven process's to perform without further explicit human direction — this handoff stops here.
