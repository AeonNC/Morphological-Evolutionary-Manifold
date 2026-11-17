"""Layer 11/12 post-finalize: results tables + review-assistant tuning for the val-selected model.

Runs after finalize_pipeline.sh (selection.json and the one-time test outputs exist). It never
touches test images. Steps:
1. Seed table (mean +- sd of val balanced accuracy per configuration) from layer11/selection.json.
2. Locked-test table for every seed-42 ladder run (test_metrics.json written by run_locked_test.py).
3. For the selected configuration's seed-42 run (the run that was test-evaluated):
   a. review policy chosen on val (scripts/review_policy_from_val.py, unchanged protocol);
   b. 'unfamiliar appearance' cut-off from val (scripts/reference_similarity_threshold.py);
   c. the val-chosen policy (top-1 prob + margin only) applied ONCE to the saved test logits
      (outputs_test.npz, written during the single test access) with the val-fitted temperature.
      No threshold is changed after this; the reuse is logged in layer11/test_output_reuse_log.jsonl.
4. Writes layer11/final_results.json + .md and layer12/app_config_selected.yaml.

Research Use Only. Internal image-level test of MLL23; not external validation.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mem.app.review_assistant import ReviewPolicy, softmax_t  # noqa: E402
from review_policy_from_val import evaluate  # noqa: E402

LADDER = ["resnet50", "efficientnet_b0", "vit_small", "vit_small_gla", "vit_small_gla_supcon"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ci_str(ci: dict, k: str) -> str:
    c = ci[k]
    return f"{c['point']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help=".../MyDrive/MEM/runs")
    a = ap.parse_args()
    R = Path(a.runs)
    L5, L7, L11, L12 = R / "layer05", R / "layer07", R / "layer11", R / "layer12"
    sel = json.loads((L11 / "selection.json").read_text())
    if sel.get("uses_test_data"):
        raise SystemExit("selection.json says it used test data; refusing")

    # 1. seed table
    seeds = {c: {"n_seeds": v["seeds"], "val_bal_acc": v["val_bal_acc"], "mean": v["mean"],
                 "sd": statistics.stdev(v["val_bal_acc"]) if v["seeds"] > 1 else None}
             for c, v in sel["table"].items()}

    # 2. locked-test table
    test = {}
    for c in LADDER:
        f = L5 / f"mll23_{c}_s42" / "test_metrics.json"
        if not f.exists():
            test[c] = None
            continue
        t = json.loads(f.read_text())
        ci = t["bootstrap_ci95_image_level"]
        row = {k: ci[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
        row["n"] = t["n"]
        if "calibration" in t:
            row["ece_uncal"] = t["calibration"]["uncalibrated"]["ece_top_label_15bin"]
            row["ece_cal"] = t["calibration"]["calibrated"]["ece_top_label_15bin"]
            row["temperature_from_val"] = t["calibration"]["temperature_from_val"]
        test[c] = row

    # 3. app tuning for the selected configuration
    chosen = sel["chosen"]
    run = f"mll23_{chosen}_s42"
    rd = L5 / run
    cal = L7 / run / "calibration.json"
    pol_out = L12 / f"review_policy_{run}_val.json"
    ref_out = L12 / f"reference_similarity_{run}.json"
    L12.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    subprocess.run([py, str(ROOT / "scripts/review_policy_from_val.py"), "--outputs-npz", str(rd / "outputs_val.npz"),
                    "--outputs-json", str(rd / "outputs_val.json"), "--calibration", str(cal),
                    "--out", str(pol_out)], check=True)
    subprocess.run([py, str(ROOT / "scripts/reference_similarity_threshold.py"), "--run-dir", str(rd),
                    "--out", str(ref_out)], check=True)
    pol_j = json.loads(pol_out.read_text())
    ref_j = json.loads(ref_out.read_text())

    review_test = None
    zt_path = rd / "outputs_test.npz"
    if zt_path.exists():
        names = json.loads((rd / "outputs_val.json").read_text())["class_order"]
        zt = np.load(zt_path, allow_pickle=False)
        probs = softmax_t(zt["logits"], float(pol_j["temperature"]))
        pol = ReviewPolicy(min_top1_prob=pol_j["chosen"]["min_top1_prob"],
                           min_margin=pol_j["chosen"]["min_margin"], min_det_conf=0.0)
        review_test = evaluate(probs, zt["labels"].astype(int), names, pol)
        with (L11 / "test_output_reuse_log.jsonl").open("a") as fh:
            fh.write(json.dumps({"at": now(), "run_id": run, "file": str(zt_path),
                                 "purpose": "apply val-chosen review policy to saved test logits once; "
                                            "no threshold changed afterwards",
                                 "policy": pol_j["chosen"]}) + "\n")

    res = {"generated_at": now(), "selection": {k: sel[k] for k in ("rule", "chosen", "tied_within_0.005")},
           "seed_table_val": seeds, "locked_test_seed42": test, "selected_run": run,
           "review_policy_val": {"chosen": pol_j["chosen"], "calib_eval_heldout": {
               k: pol_j["calib_eval_heldout"][k] for k in ("review_fraction", "confident_error",
                                                            "errors_caught_by_review", "accuracy_all")}},
           "review_policy_on_test": None if review_test is None else {
               k: review_test[k] for k in ("n", "review_fraction", "confident_error",
                                           "errors_caught_by_review", "accuracy_all")},
           "review_policy_on_test_per_class": None if review_test is None else review_test["per_class"],
           "reference_similarity": {k: ref_j[k] for k in ("min_reference_similarity", "error_rate_below_cutoff",
                                                          "error_rate_above_cutoff", "n_below", "n_val")},
           "disclaimer": "Research Use Only. Image-level internal test split of MLL23 (no patient ids); "
                         "not external validation, not clinical performance."}
    (L11 / "final_results.json").write_text(json.dumps(res, indent=1, default=float))

    md = ["# Final results (auto-generated by scripts/post_finalize.py)", "", "Research Use Only.", "",
          f"Selection rule: {sel['rule']}. **Chosen: {chosen}** (tied within 0.005: {sel['tied_within_0.005']}).", "",
          "## Validation balanced accuracy across seeds", "", "| Configuration | Seeds | Values | Mean | SD |",
          "|---|---|---|---|---|"]
    for c, v in seeds.items():
        sd = f"{v['sd']:.3f}" if v["sd"] is not None else "n/a (1 seed)"
        md.append(f"| {c} | {v['n_seeds']} | {', '.join(f'{x:.3f}' for x in v['val_bal_acc'])} | {v['mean']:.3f} | {sd} |")
    md += ["", "## Locked internal test (seed-42 runs, evaluated once; 95% image-level bootstrap CI)", "",
           "| Configuration | n | Balanced acc. | Accuracy | Macro-F1 | ECE uncal -> cal |", "|---|---|---|---|---|---|"]
    for c, t in test.items():
        if t is None:
            md.append(f"| {c} | not evaluated | | | | |")
            continue
        ece = f"{t['ece_uncal']:.3f} -> {t['ece_cal']:.3f}" if "ece_cal" in t else "n/a"
        md.append(f"| {c} | {t['n']} | {ci_str(t, 'balanced_accuracy')} | {ci_str(t, 'accuracy')} | "
                  f"{ci_str(t, 'macro_f1')} | {ece} |")
    e = res["review_policy_val"]["calib_eval_heldout"]
    md += ["", f"## Review assistant ({run})", "",
           f"Policy chosen on val calib_fit: {pol_j['chosen']}.", "",
           f"- Val held-out half: review {e['review_fraction']:.1%}, error among confident {e['confident_error']:.2%}, "
           f"errors routed to review {e['errors_caught_by_review']:.1%}."]
    if review_test:
        md.append(f"- Locked test (policy fixed beforehand): review {review_test['review_fraction']:.1%}, "
                  f"error among confident {review_test['confident_error']:.2%}, errors routed to review "
                  f"{review_test['errors_caught_by_review']:.1%}, overall accuracy {review_test['accuracy_all']:.3f}.")
    md.append(f"- Unfamiliar-appearance cut-off (val 1st percentile): {ref_j['min_reference_similarity']:.3f}.")
    (L11 / "final_results.md").write_text("\n".join(md) + "\n")

    cfg = (ROOT / "configs/app/review_assistant.yaml").read_text()
    old = "mll23_efficientnet_b0_s42"
    cfg = cfg.replace(f"layer05/{old}", f"layer05/{run}").replace(f"layer07/{old}", f"layer07/{run}")
    cfg = cfg.replace(f"docs/evidence/review_policy_{old}_val.json", f"docs/evidence/review_policy_{run}_val.json")
    cfg = cfg.replace("min_reference_similarity: 0.912",
                      f"min_reference_similarity: {ref_j['min_reference_similarity']:.3f}")
    (L12 / "app_config_selected.yaml").write_text(cfg)
    print("\n".join(md))
    print("POST_FINALIZE_DONE", now())


if __name__ == "__main__":
    main()
