#!/usr/bin/env bash
# Run the Layer 05/06 ablation ladder sequentially on one GPU (one factor changed per step).
# Usage: bash scripts/queue_layer06.sh LOCK DATA_ROOT RUNS_ROOT CACHE_DIR [WAIT_PID]
set -u
LOCK=$1; DATA=$2; RUNS=$3; CACHE=$4; WAIT=${5:-}
cd "$(dirname "$0")/.."
if [ -n "$WAIT" ]; then while kill -0 "$WAIT" 2>/dev/null; do sleep 30; done; fi
run () {  # run_id, extra args...
  id=$1; shift
  if [ -f "$RUNS/$id/val_metrics.json" ]; then echo "skip $id (done)"; return; fi
  echo "=== $id $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
  python scripts/run_cell_classifier.py --run-id "$id" --lock "$LOCK" --data-root "$DATA" --runs-root "$RUNS" \
      --epochs 15 --batch-size 64 --workers 1 --cache-dir "$CACHE" "$@" || echo "FAILED $id"
}
run mll23_efficientnet_b0_s42 --backbone efficientnet_b0
run mll23_vit_small_s42       --backbone vit_small
run mll23_vit_small_gla_s42   --backbone vit_small --gla
run mll23_vit_small_gla_supcon_s42 --backbone vit_small --gla --supcon
echo "QUEUE_DONE $(date -u +%FT%TZ)"
