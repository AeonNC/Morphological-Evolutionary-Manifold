# Mock peer review of `docs/PAPER_DRAFT.md` (2026-11-19)

Research Use Only. This is an internal, adversarial review written by the AI assistant (Claude) under the standing delegation. It is **not** an independent review: the same assistant helped produce the work, so it may miss what a fresh reader would see. Before submission, the guide or a colleague outside the project should do a real read. Every factual statement below refers to a repository artefact or to a source checked on 2026-11-19. Each point carries an evidence label.

**Draft reviewed:** commit c134b18, `docs/PAPER_DRAFT.md`.
**Simulated target:** an SCI-indexed journal in medical image analysis or computational pathology (methods/evaluation track).

## Summary verdict
**Major revision. Not submittable yet.** The engineering and leakage controls are a real strength and are unusually well documented: pre-registration, one-time locked test, access logs, hashes. But the manuscript does not yet say clearly what its *one* contribution is. One dataset licence is unresolved, which blocks submission outright. And the strongest-looking number (13A AUROC 1.00) is the one most open to a confounding explanation.

---

## Reviewer 1 — methods and statistics

**R1.1 (major) — independence unit on MLL23.** The classification results use an image-level split, because MLL23 releases no patient identifiers. The data paper describes 18 per-class ZIP archives, with images named by class and a running number, and does not mention patient metadata (Shetab Boushehri et al., *Sci Data* 2025; checked 2026-11-19). Cells from one patient can therefore sit in both train and test. The duplicate audit removes duplicate images, not same-patient correlation. *Fact.* All MLL23 figures, including the locked test of 0.836, are likely optimistic relative to patient-level evaluation. *Inference.*
→ *Required:* keep the caveat in the abstract (already there) **and** in the first results table caption. Do not compare these numbers to patient-level results elsewhere without the caveat.

**R1.2 (major) — confidence intervals ignore clustering.** Bootstrap resampling is at image level (§2.4), so the CIs are too narrow if cells cluster by patient. *Fact (method); inference (direction of bias).*
→ *Required:* say explicitly that the CIs are lower bounds on uncertainty. For patient-level analyses (13A/13B), resample patients, as the 13B CI already does (patient bootstrap, `layer13_results.md`).

**R1.3 (major) — the ladder is single-seed for the ViT variants.** Seed variation is up to 0.057 balanced accuracy (ResNet-50), larger than most ladder steps (§3.6). The GLA gain (+0.056 [0.036, 0.082]) is from one seed. The draft already says single-seed gaps should not be read as architecture effects. That conflicts with presenting "GLA adds +0.056" in the abstract. *Fact.*
→ *Required:* either qualify the GLA claim in the abstract ("single seed"), or run seeds 43/44 for ViT-S and ViT-S+GLA (about 4 × 25 min T4 GPU; new GPU work, decision for the team).

**R1.4 (minor) — val-to-test drop.** The three best val models lost 0.02–0.03 on test (§3.6). The draft explains this as selection on val, which is reasonable. Reporting the val→test gap for every model in one table would make that visible. *Fact.*

**R1.5 (minor) — balanced accuracy with tiny classes.** Several classes have fewer than 30 val images (for example, reactive lymphocyte n = 5 in val). Each of them weighs 1/18 of balanced accuracy, so one or two images move the metric. *Fact (counts in `val_metrics.json`).*
→ *Suggested:* report balanced accuracy over classes with n ≥ 30 as a secondary metric, and give per-class recall in the supplement.

**R1.6 (minor) — multiplicity.** Many comparisons are reported (ladder, stain, topology, rare-cell), but only the selection rule and Layers 08/09/13 were pre-registered. *Fact.*
→ *Suggested:* label each comparison as pre-registered or exploratory in the tables.

## Reviewer 2 — clinical and haematology relevance

**R2.1 (major) — 13A: confounding not excluded.** The AML (RUNX1::RUNX1T1) vs control separation is complete (AUROC 1.00), but the margin is narrow (0.061 vs 0.067). The signal sits mostly in the "atypical promyelocyte" class, and that class is named after a different leukaemia (APL) (§3.8). Both cohorts come from one laboratory. If cases and controls were acquired at different times or with different scanner settings, the classifier could separate them through acquisition differences rather than morphology. Nothing in the current analysis rules that out. *Inference (plausible alternative explanation, not shown).*
→ *Required:* add this as an explicit limitation. *Optional experiment* (Colab, mostly CPU, ~1–2 h): a negative-control classifier on image statistics only (colour histograms, focus measure, background intensity), with patient-level CV. If that classifier also separates the groups, the morphology claim is weakened.

**R2.2 (major) — no hard negatives.** The controls are not MDS, reactive or other AML subtypes. So 13A shows separation of one subtype from controls, not leukaemia detection. The draft says this in §5. It also needs to say it wherever the case flag is mentioned (§3.8, discussion point 7, app). *Fact.*

**R2.3 (major) — case-flag threshold derived on the same cohort.** The ≥ 10.4 % / ≥ 25-cell rule came from 13A data (nested CV for its estimate, but the final threshold used all of 13A). *Fact (DECISIONS 2026-11-18 16:20).*
→ *Required:* call it "proposed, not validated" everywhere, including the app's wording.

**R2.4 (minor) — review assistant: time savings are not measured.** 22.7 % of cells routed to review, with 0.54 % error among confident cells, is a selective-classification result on curated single-cell images. It is not a workflow result. *Fact.*
→ *Required:* remove or qualify any wording that implies time saved. Relate the routing to the selective-classification literature (Geifman & El-Yaniv, NeurIPS 2017; checked).

**R2.5 (minor) — 13B is a different task.** C-NMC 2019 has pre-segmented B-ALL vs normal cells, with patient-disjoint official folds. The 13B model is biased towards ALL (specificity 6/14 at 0.5). Published C-NMC results usually report cell-level weighted F1 on the challenge test set (for example 88.91 %, Prellberg & Kramer 2019, checked). Those numbers are not comparable to MEM's fold-2 patient-level AUROC. *Fact.*
→ *Suggested:* report cell-level weighted F1 on fold 2 as well, and label it clearly as a different split. The saved `outputs_test.npz` makes this a CPU-only computation, with no new test access needed beyond the saved outputs.

## Reviewer 3 — contribution, framing and reproducibility

**R3.1 (major) — what is the contribution?** The draft covers detection, an 18-class ladder, calibration, topology, rare-cell screening, a knowledge graph, an app and patient-level tests. Most branch results are negative or exploratory: topology mostly measures cell count, label-free anomaly detection fails, and bag-level screening is limited by false alerts. A reviewer will ask what one claim the paper defends. *Inference.*
→ *Suggested framing (team decision):* "A leakage-controlled, pre-registered evaluation of morphology classification and its downstream uses on public blood-cell data: what holds up and what does not". The negative results then become findings, not loose ends. Move the knowledge graph and the app description to supplementary material or a short section.

**R3.2 (major) — novelty must be stated carefully.** The MLL23 data paper reports no classification baseline, models, splits or metrics; its technical validation is qualitative (checked 2026-11-19). So MEM may be among the first to report leakage-audited 18-class results on MLL23. That is *unverified*: other groups may have published since. *Unverified.*
→ *Required before claiming it:* a literature search for MLL23 results (Google Scholar or Semantic Scholar, "MLL23"). Use "to our knowledge" only after that search.

**R3.3 (major) — governance blocker.** The MLL-Helmholtz licence is still UNKNOWN, and the dataset was used before licence review (DECISIONS 2026-11-18 16:20). *Fact.* A journal's data-availability and ethics statements need this resolved. If the licence forbids this use, 13A must be withdrawn.

**R3.4 (minor) — related work is missing.** The draft has no related-work section and 6 references. At minimum it needs single-cell AML morphology classification (Matek et al., *Nat Mach Intell* 2019; checked), WBC classification under domain shift (Tsutsui et al., ICASSP 2023; checked), leakage in ML-based science (Kapoor & Narayanan, *Patterns* 2023; checked), and pitfalls in medical-imaging ML (Varoquaux & Cheplygina, *npj Digit Med* 2022; checked). Methods references also belong here: ResNet, EfficientNet (Tan & Le, ICML 2019; checked), ViT, SupCon (Khosla et al., NeurIPS 2020; checked), temperature scaling (Guo et al., ICML 2017; checked), Reinhard (*IEEE CG&A* 2001; checked), Macenko (ISBI 2009; checked), Deep SVDD (Ruff et al., ICML 2018, PMLR 80:4393–4402; checked, which resolves the "[verify]" mark on reference 4), YOLO11 (Ultralytics software citation; checked), TXL-PBC (Gan et al., arXiv 2407.13214; checked).

**R3.5 (minor) — reporting checklist.** For journals in this area, a CLAIM checklist is likely to be requested: CLAIM 2024 update, Tejani et al., *Radiol Artif Intell* 2024, doi 10.1148/ryai.240300 (checked). Most items are already covered by the repo's documentation. *Inference.*

**R3.6 (minor) — wording.** MLL23 images are Pappenheim-stained (May-Grünwald-Giemsa type; data paper, checked). Use the dataset's own term where staining is discussed. The stain results doc says "MGG", which fits but should match the paper. *Fact.*

**R3.7 (strength) — reproducibility.** Frozen commits, config hashes, membership-lock hashes, access-logged one-time test, run manifests with environment fingerprints, and erratum entries are exactly what reviewers ask for and rarely get. *Fact.* Point to this in the abstract or contributions, together with a code and data-availability statement.

---

## Action list

| # | Action | Type | Effort | Who |
|---|---|---|---|---|
| 1 | Resolve the MLL-Helmholtz licence (R3.3) | blocker | 10 min | **person** |
| 2 | Literature check for prior MLL23 results (R3.2) | required | ~1 h | Claude (web) + team check |
| 3 | Reframe the contribution and title; move KG/app to the supplement (R3.1) | required | team decision | team |
| 4 | Add limitations: 13A acquisition confound, no hard negatives, flag not validated, CIs ignore clustering (R2.1–2.3, R1.2) | required | ~30 min writing | Claude |
| 5 | Qualify the single-seed GLA claim in the abstract (R1.3) | required | 5 min | Claude |
| 6 | Related-work section and full reference list (R3.4) | required | ~1.5 h | Claude |
| 7 | Remove time-saving wording; cite selective classification (R2.4) | required | 15 min | Claude |
| 8 | 13B cell-level weighted F1 from saved outputs (R2.5) | **done**: weighted F1 0.818 | — | — |
| 9 | Balanced accuracy on classes with n ≥ 30, per-class table (R1.5) | **done**: test 0.894 [0.882, 0.907] | — | — |
| 10 | Negative-control image-statistics classifier for 13A (R2.1) | **done 2026-11-19**: acquisition AUROC 0.990 → 13A morphology interpretation weakened (`docs/evidence/layer13_negative_control.md`) | — | — |
| 11 | Seeds 43/44 for ViT-S and ViT-S+GLA (R1.3) | optional experiment | ~1.7 GPU-h T4 | team decision |
| 12 | CLAIM 2024 checklist (R3.5) | required at submission | ~1 h | Claude |

Nothing in the draft has been changed by this review. Items 4–9 and 12 touch the manuscript, and paper work starts only when the team says so.
