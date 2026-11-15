"""Choose the review-assistant thresholds on validation data only, and report them honestly.

Protocol (fixed before looking at results):
- Calibrated probabilities = softmax(logits / T) with T from the run's Layer 07 calibration
  (fitted on the calib_fit half of val).
- Thresholds are chosen on the calib_fit half; the chosen policy is then reported on the
  calib_eval half (held out from both the temperature fit and the threshold choice).
- Selection target: among cells the assistant would show as "confident", overall error
  <= --max-confident-error (default 1%), and per-class error <= --max-class-error (default 5%)
  for every class with >= 20 confident cells; among policies meeting both, the one sending the
  fewest cells to review wins. Detection confidence is not involved (single-cell images).
- Val was also used for checkpoint selection, so these are optimistic; the locked test or a
  new dataset is needed for an unbiased number.

Research Use Only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.app.review_assistant import ReviewPolicy, review_reasons, softmax_t  # noqa: E402
from mem.evaluation.calibration_protocol import split_for_calibration  # noqa: E402


def evaluate(probs, labels, names, policy):
    flags = np.array([bool(review_reasons(p, names, 1.0, policy)) for p in probs])
    pred = probs.argmax(1)
    conf = ~flags
    err = (pred != labels)
    per_class = {}
    for k, n in enumerate(names):
        m = conf & (labels == k)
        per_class[n] = {"confident": int(m.sum()), "confident_errors": int(err[m].sum()),
                        "review": int((flags & (labels == k)).sum())}
    return {
        "n": int(len(labels)),
        "review_fraction": float(flags.mean()),
        "confident_error": float(err[conf].mean()) if conf.any() else 0.0,
        "errors_caught_by_review": float(flags[err].mean()) if err.any() else 1.0,
        "accuracy_all": float((~err).mean()),
        "per_class": per_class,
    }


def meets(r, max_err, max_cls):
    if r["confident_error"] > max_err:
        return False
    return all(v["confident_errors"] / v["confident"] <= max_cls
               for v in r["per_class"].values() if v["confident"] >= 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-npz", required=True)
    ap.add_argument("--outputs-json", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-confident-error", type=float, default=0.01)
    ap.add_argument("--max-class-error", type=float, default=0.05)
    a = ap.parse_args()

    meta = json.loads(Path(a.outputs_json).read_text())
    cal = json.loads(Path(a.calibration).read_text())
    if cal["run_id"] != meta["run_id"]:
        raise SystemExit(f"calibration is for {cal['run_id']}, outputs for {meta['run_id']}")
    z = np.load(a.outputs_npz, allow_pickle=False)
    names = meta["class_order"]
    ids = [str(i) for i in z["ids"]]
    y = z["labels"].astype(int)
    probs = softmax_t(z["logits"], float(cal["temperature"]))
    fit, ev = split_for_calibration(ids, y)
    if (len(fit), len(ev)) != (cal["n_fit"], cal["n_eval"]):
        raise SystemExit("val halves differ from the calibration file's; refusing")

    grid = []
    for t1, mg in itertools.product([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99],
                                    [0.0, 0.1, 0.2, 0.3, 0.5]):
        pol = ReviewPolicy(min_top1_prob=t1, min_margin=mg, min_det_conf=0.0)
        r = evaluate(probs[fit], y[fit], names, pol)
        grid.append({"min_top1_prob": t1, "min_margin": mg, "fit": {k: r[k] for k in
                     ("review_fraction", "confident_error", "errors_caught_by_review")},
                     "meets_target": meets(r, a.max_confident_error, a.max_class_error)})
    ok = [g for g in grid if g["meets_target"]]
    if not ok:
        raise SystemExit("no policy in the grid meets the target on calib_fit; widen the grid or relax the target")
    best = min(ok, key=lambda g: (g["fit"]["review_fraction"], -g["min_top1_prob"]))
    pol = ReviewPolicy(min_top1_prob=best["min_top1_prob"], min_margin=best["min_margin"], min_det_conf=0.0)
    out = {
        "run_id": meta["run_id"], "temperature": float(cal["temperature"]),
        "protocol": __doc__.split("Protocol")[1].split("Research Use Only")[0].strip(),
        "target": {"max_confident_error": a.max_confident_error, "max_class_error": a.max_class_error},
        "chosen": {"min_top1_prob": best["min_top1_prob"], "min_margin": best["min_margin"]},
        "calib_fit": evaluate(probs[fit], y[fit], names, pol),
        "calib_eval_heldout": evaluate(probs[ev], y[ev], names, pol),
        "grid_on_calib_fit": grid,
        "caveat": "val also chose the checkpoint; detector confidence not modelled; image-level split",
        "disclaimer": "Research Use Only.",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    e = out["calib_eval_heldout"]
    print(f"chosen {out['chosen']} | held-out half: review {e['review_fraction']:.1%}, "
          f"error among confident {e['confident_error']:.2%}, errors routed to review "
          f"{e['errors_caught_by_review']:.1%}, overall acc {e['accuracy_all']:.3f}")


if __name__ == "__main__":
    main()
