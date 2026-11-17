"""Build the review assistant's validation track record for one classifier run (val only).

    python scripts/build_track_record.py --run-dir RUNS/layer05/<run> --calibration RUNS/layer07/<run>/calibration.json \
        --out RUNS/layer12/track_record_<run>.json

Uses outputs_val.npz/json (same checkpoint, enforced) and the val-fitted temperature. Never reads test.
Research Use Only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.app.explain import TrackRecord  # noqa: E402
from mem.app.review_assistant import softmax_t  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--calibration", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rd = Path(a.run_dir)
meta = json.loads((rd / "outputs_val.json").read_text())
if meta.get("split", "val") != "val":
    raise SystemExit("track record must be built from val outputs")
cal = json.loads(Path(a.calibration).read_text())
if cal["run_id"] != meta["run_id"]:
    raise SystemExit(f"calibration is for {cal['run_id']}, outputs for {meta['run_id']}")
z = np.load(rd / "outputs_val.npz", allow_pickle=False)
t = TrackRecord.build(softmax_t(z["logits"], float(cal["temperature"])), z["labels"], meta["class_order"],
                      run_id=meta["run_id"], checkpoint_sha256=meta["checkpoint_sha256"],
                      temperature=float(cal["temperature"]),
                      source="validation partition (also used for checkpoint and threshold selection; mildly optimistic)")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(t.to_json(), indent=1))
for n in t.names:
    r = t.by_pred[n]
    w = r["when_wrong_actually"][0]["label"] if r["when_wrong_actually"] else "-"
    print(f"{n:28s} suggested {r['n_suggested']:5d}  precision {r['precision'] if r['precision'] is None else round(r['precision'], 3)}  "
          f"top confusion {w}")
print("wrote", a.out)
