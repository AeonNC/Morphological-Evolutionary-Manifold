#!/usr/bin/env bash
# Single-process cache rebuild -> reproduction check against a s42 checkpoint -> relaunch remaining queue.
# Usage (Colab, from a setsid background): bash rebuild_cache_and_requeue.sh
set -eu
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
cd /content/mem_cur
echo "=== rebuild $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
python - <<'EOF'
import sys
sys.path.insert(0, "src")
from pathlib import Path
from mem.detection.membership_lock import MembershipLock
from mem.data.locked_image_dataset import LockedImageDataset, build_uint8_cache
lock = MembershipLock.load(Path("/content/drive/MyDrive/MEM/runs/layer02/mll23/mll23_membership_lock.json"))
lock.verify(require_approval=True)
names = sorted({m["label"] for m in lock.members.values()})
mapping = {n: i for i, n in enumerate(names)}
for sp in ("train", "val"):
    out = Path(f"/content/mll23_cache/{lock.membership_hash[:12]}_{sp}_224.npy")
    build_uint8_cache(LockedImageDataset(lock, sp, Path("/content/mll23_data"), mapping), out, 224)
    print("built", out, flush=True)
EOF
echo "=== verify $(date -u +%FT%TZ)"
python scripts/dump_val_logits.py --runs-root $R/layer05 --run-id mll23_efficientnet_b0_s42 --split val
python -c "import json; c=json.load(open('$R/layer05/mll23_efficientnet_b0_s42/outputs_val.json'))['reproduction_check']; print('VERIFY', c); assert c['abs_count_difference'] == 0, c"
echo "=== requeue $(date -u +%FT%TZ)"
cp scripts/queue_seeds.sh /content/queue_seeds.sh
bash /content/queue_seeds.sh /content/mem $LOCK /content/mll23_data $R/layer05 /content/mll23_cache none
bash scripts/queue_layer09_excluded.sh /content/mem_cur $LOCK /content/mll23_data $R /content/mll23_cache none || true
bash scripts/queue_layer08_more.sh /content/mem_cur $R none || true
bash scripts/finalize_pipeline.sh /content/mem_cur $R none
echo "ALL_DONE $(date -u +%FT%TZ)"
