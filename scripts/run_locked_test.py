"""Layer 11 CLI: evaluate one finished classifier run on the locked test partition, ONCE.

    python scripts/run_locked_test.py --run-dir RUNS/layer05/<run> --work-dir /content/test_cache \
        --requested-by "NAME" --reason "why this run is the reported model" [--calibration RUNS/layer07/<run>/calibration.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mem.evaluation.locked_test_classifier import evaluate_classifier_test_once  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--work-dir", required=True)
ap.add_argument("--requested-by", required=True)
ap.add_argument("--reason", required=True)
ap.add_argument("--calibration", default=None)
a = ap.parse_args()
r = evaluate_classifier_test_once(Path(a.run_dir), reason=a.reason, requested_by=a.requested_by,
                                  work_dir=Path(a.work_dir),
                                  calibration_json=Path(a.calibration) if a.calibration else None)
print(json.dumps({k: r[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "n")}, indent=1))
print(json.dumps(r["bootstrap_ci95_image_level"], indent=1))
if "calibration" in r:
    print("ECE uncal", r["calibration"]["uncalibrated"]["ece_top_label_15bin"],
          "cal", r["calibration"]["calibrated"]["ece_top_label_15bin"])
