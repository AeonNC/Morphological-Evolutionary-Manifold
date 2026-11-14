#!/usr/bin/env bash
# Seed-variance runs for Layer 05 (same frozen code as the ladder). Run from the repo used for the ladder.
# Usage: bash queue_seeds.sh REPO LOCK DATA_ROOT RUNS_ROOT CACHE_DIR WAIT_PID
set -u
REPO=$1; LOCK=$2; DATA=$3; RUNS=$4; CACHE=$5; WAIT=$6
cd "$REPO"
[ "$WAIT" = none ] || while kill -0 "$WAIT" 2>/dev/null; do sleep 30; done
for s in 43 44; do
  for b in efficientnet_b0 resnet50; do
    id="mll23_${b}_s${s}"
    if [ -f "$RUNS/$id/val_metrics.json" ]; then echo "skip $id"; continue; fi
    echo "=== $id $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
    python scripts/run_cell_classifier.py --run-id "$id" --lock "$LOCK" --data-root "$DATA" --runs-root "$RUNS" \
      --epochs 15 --batch-size 64 --workers 1 --cache-dir "$CACHE" --backbone "$b" --seed "$s" || echo "FAILED $id"
  done
done
echo "SEEDS_DONE $(date -u +%FT%TZ)"
