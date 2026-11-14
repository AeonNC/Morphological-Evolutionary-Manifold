"""Layer 07: post-hoc temperature scaling on a run's dumped val logits.

    python scripts/run_calibration.py --runs-root RUNS/layer05 --run-id mll23_efficientnet_b0_s42 \
        --out-root RUNS/layer07

Uses mem.evaluation.calibration_protocol.run_calibration: membership checked
against the run's lock, temperature fitted on one val half, assessed on the
other. Test logits are never produced or read. Research Use Only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mem.detection.membership_lock import MembershipLock  # noqa: E402
from mem.evaluation.calibration_protocol import run_calibration  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--run-id", action="append", required=True)
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    for rid in a.run_id:
        rd = Path(a.runs_root) / rid
        man = json.loads((rd / "run_manifest.json").read_text())
        npz = rd / "outputs_val.npz"
        d = np.load(npz)
        lock = MembershipLock.load(Path(man["config"]["lock_path"]))
        res = run_calibration([str(x) for x in d["ids"]], d["logits"].astype(np.float64), d["labels"], lock)
        res.update(run_id=rid, input_sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),
                   membership_hash=lock.membership_hash, created_at=datetime.now(timezone.utc).isoformat(),
                   disclaimer="Research Use Only. Calibrated confidence is not a clinical probability.")
        out = Path(a.out_root) / rid
        out.mkdir(parents=True, exist_ok=True)
        (out / "calibration.json").write_text(json.dumps(res, indent=1, default=float))
        b, af = res["calib_eval_before"], res["calib_eval_after"]
        print(rid, f"T={res['temperature']:.3f}", "eval ECE", round(b["ece_top_label_15bin"], 4), "->", round(af["ece_top_label_15bin"], 4),
              "NLL", round(b["nll"], 4), "->", round(af["nll"], 4), flush=True)


if __name__ == "__main__":
    main()
