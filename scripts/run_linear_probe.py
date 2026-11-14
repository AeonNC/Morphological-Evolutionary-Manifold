"""Launch the Layer 05 frozen-feature linear probe (uses the uint8 cache built by the classifier runs).

  python scripts/run_linear_probe.py --run-id mll23_probe_resnet50_imagenet --lock L.json \
      --cache-dir /content/mll23_cache --runs-root /content/drive/MyDrive/MEM/runs/layer05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.training.linear_probe import ProbeConfig, run_linear_probe  # noqa: E402

ap = argparse.ArgumentParser()
for a in ("--run-id", "--lock", "--cache-dir", "--runs-root"):
    ap.add_argument(a, required=True)
ap.add_argument("--extractor", default="resnet50_imagenet")
ap.add_argument("--C", type=float, default=1.0)
a = ap.parse_args()
d = run_linear_probe(ProbeConfig(run_id=a.run_id, lock_path=a.lock, cache_dir=a.cache_dir, runs_root=a.runs_root,
                                 extractor=a.extractor, C=a.C))
print(json.dumps(json.loads((d / "run_manifest.json").read_text())["val_summary"], indent=1))
