#!/usr/bin/env bash
# Runs every remaining post-training step once all GPU queues are done.
# Usage: bash finalize_pipeline.sh REPO RUNS(=.../MEM/runs) WAIT_PID [WAIT_PID ...]
set -u
REPO=$1; RUNS=$2; shift 2
cd "$REPO"
for p in "$@"; do [ "$p" = none ] && continue; while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
L5=$RUNS/layer05; L7=$RUNS/layer07
echo "=== finalize start $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
LADDER="mll23_resnet50_s42 mll23_efficientnet_b0_s42 mll23_vit_small_s42 mll23_vit_small_gla_s42 mll23_vit_small_gla_supcon_s42"
SEEDS="mll23_efficientnet_b0_s43 mll23_efficientnet_b0_s44 mll23_resnet50_s43 mll23_resnet50_s44"
for r in $LADDER $SEEDS; do
  [ -f "$L5/$r/val_metrics.json" ] || { echo "missing $r (not finished)"; continue; }
  [ -f "$L5/$r/outputs_val.npz" ] || python scripts/dump_val_logits.py --runs-root "$L5" --run-id "$r" --split val --split train
  [ -f "$L7/$r/calibration.json" ] || python scripts/run_calibration.py --runs-root "$L5" --run-id "$r" --out-root "$L7"
done
args=""; for r in $LADDER; do [ -f "$L5/$r/outputs_val.npz" ] && args="$args --run $r"; done
python scripts/run_bootstrap_ci.py --runs-root "$L5" --out "$L7/bootstrap_ci_ladder.json" $args \
  --pair mll23_efficientnet_b0_s42:mll23_resnet50_s42 --pair mll23_vit_small_gla_s42:mll23_vit_small_s42 \
  --pair mll23_vit_small_gla_supcon_s42:mll23_vit_small_gla_s42
python scripts/select_reported_model.py --runs-root "$L5" --out "$RUNS/layer11/selection.json"
for r in $LADDER; do
  [ -f "$L5/$r/val_metrics.json" ] || continue
  python scripts/run_locked_test.py --run-dir "$L5/$r" --work-dir /content/test_cache \
    --requested-by "AI assistant (Claude) under standing delegation from Nikhil S A" \
    --reason "Pre-registered Layer 11 rule (docs/DECISIONS.md 2026-11-14): every completed seed-42 ladder run evaluated once; primary model chosen on val" \
    --calibration "$L7/$r/calibration.json" || echo "TEST FAILED $r"
done
echo "FINALIZE_DONE $(date -u +%FT%TZ)"
