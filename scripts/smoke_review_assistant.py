"""End-to-end wiring check for the review assistant on a few images (no UI).

Usage: python scripts/smoke_review_assistant.py --config configs/app/review_assistant.yaml IMG [IMG ...]
Only use train/val images (never the locked test partition). Prints one line per image and
writes the full reports next to --out. This checks that the parts connect; it is not an
accuracy evaluation.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.app.review_app import load_config, policy_from_json  # noqa: E402
from mem.app.review_assistant import SmearReviewPipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", default="/content/review_smoke")
ap.add_argument("images", nargs="+")
a = ap.parse_args()
cfg = load_config(a.config)
pol = policy_from_json(cfg["review_policy_json"], cfg.get("always_review_labels", []))
pipe = SmearReviewPipeline(Path(cfg["detector_weights"]), Path(cfg["classifier_run_dir"]),
                           Path(cfg["calibration_json"]), pol, device=cfg.get("device"))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for p in a.images:
    rep, calls = pipe.analyse(Path(p).read_bytes())
    (out / f"{Path(p).stem}.json").write_text(json.dumps(rep, indent=1))
    print(Path(p).name, "| cells", len(calls), "|",
          [(c.label, round(c.prob, 2), "REVIEW" if c.needs_review else "ok") for c in calls][:5])
