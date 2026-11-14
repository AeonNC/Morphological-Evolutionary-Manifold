#!/usr/bin/env bash
# Layer 09 fair middle condition: EfficientNet-B0 trained WITHOUT the three target classes,
# then dump embeddings and rerun the rare-cell benchmark with all three feature sets.
# Usage: bash queue_layer09_excluded.sh REPO LOCK DATA_ROOT RUNS_ROOT(=.../runs) CACHE_DIR WAIT_PID
set -u
REPO=$1; LOCK=$2; DATA=$3; RUNS=$4; CACHE=$5; WAIT=$6
cd "$REPO"
[ "$WAIT" = none ] || while kill -0 "$WAIT" 2>/dev/null; do sleep 30; done
id=mll23_efficientnet_b0_excl_targets_s42
echo "=== $id $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
python scripts/run_cell_classifier.py --run-id "$id" --lock "$LOCK" --data-root "$DATA" --runs-root "$RUNS/layer05" \
  --epochs 15 --batch-size 64 --workers 1 --cache-dir "$CACHE" --backbone efficientnet_b0 --seed 42 \
  --exclude-label myeloblast --exclude-label promyelocyte_atypical --exclude-label hairy_cell || { echo "FAILED $id"; exit 1; }
python scripts/dump_val_logits.py --runs-root "$RUNS/layer05" --run-id "$id" --split val --split train || exit 1
python scripts/run_rare_cell_benchmark.py --lock "$LOCK" --out-root "$RUNS/layer09_v2" \
  --features probe="$RUNS/layer05/mll23_probe_resnet50_imagenet" \
  --features effb0_excl="$RUNS/layer05/$id" \
  --features effb0="$RUNS/layer05/mll23_efficientnet_b0_s42"
python scripts/summarize_layer09.py "$RUNS/layer09_v2/rare_cell_benchmark.json"
echo "L9X_DONE $(date -u +%FT%TZ)"
