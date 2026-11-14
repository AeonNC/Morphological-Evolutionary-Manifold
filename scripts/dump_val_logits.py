"""CLI: dump logits/embeddings of finished Layer 05/06 runs (train or val only).

Example:
    python scripts/dump_val_logits.py --runs-root /content/drive/MyDrive/MEM/runs/layer05 \
        --run-id mll23_resnet50_s42 --split val
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mem.training.dump_outputs import dump_run_outputs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--run-id", action="append", required=True)
    ap.add_argument("--split", action="append", choices=["train", "val"], required=True)
    a = ap.parse_args()
    for rid in a.run_id:
        for sp in a.split:
            print(rid, sp, dump_run_outputs(Path(a.runs_root) / rid, sp, repo_root=ROOT), flush=True)


if __name__ == "__main__":
    main()
