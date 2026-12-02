"""Launch a locked single-cell classifier run (Layers 05/06 ablation ladder).

  python scripts/run_cell_classifier.py --run-id mll23_resnet50_s42 --lock L.json \
      --data-root /content/mll23_data --runs-root /content/drive/MyDrive/MEM/runs/layer05 \
      --backbone resnet50 [--gla] [--supcon] [--epochs 15] [--seed 42]

Ladder (change one factor at a time): resnet50 | efficientnet_b0 -> vit_small
-> vit_small --gla -> vit_small --gla --supcon.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mem.training.cell_classifier_run import CellRunConfig, run_cell_classifier  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--gla", action="store_true")
    ap.add_argument("--supcon", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--exclude-label", action="append", default=[],
                    help="withhold this class from training and selection (repeatable)")
    ap.add_argument("--stain-aug", default="none", choices=["none", "hed_light"],
                    help="extra colour augmentation (cache path only); default none")
    a = ap.parse_args(argv)
    cfg = CellRunConfig(run_id=a.run_id, lock_path=a.lock, data_root=a.data_root, runs_root=a.runs_root,
                        backbone=a.backbone, pretrained=not a.no_pretrained, use_gla=a.gla, supcon=a.supcon,
                        epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, seed=a.seed,
                        image_size=a.image_size, workers=a.workers, cache_dir=a.cache_dir,
                        exclude_labels=a.exclude_label, stain_aug=a.stain_aug)
    run_dir = run_cell_classifier(cfg, repo_root=REPO)
    print(json.dumps(json.loads((run_dir / "run_manifest.json").read_text())["val_summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
