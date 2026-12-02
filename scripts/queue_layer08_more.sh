#!/usr/bin/env bash
# Layer 08 on additional embeddings (seed runs + ViT ladder) once their training is done. CPU only.
# Usage: bash queue_layer08_more.sh REPO RUNS(=.../MEM/runs) WAIT_PID
set -u
REPO=$1; RUNS=$2; WAIT=$3
cd "$REPO"
[ "$WAIT" = none ] || while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
for r in mll23_vit_small_s42 mll23_vit_small_gla_s42 mll23_vit_small_gla_supcon_s42 \
         mll23_efficientnet_b0_s43 mll23_efficientnet_b0_s44 mll23_resnet50_s43 mll23_resnet50_s44; do
  d=$RUNS/layer05/$r
  [ -f "$d/val_metrics.json" ] || { echo "skip $r (not trained)"; continue; }
  [ -f "$d/outputs_train.npz" ] || python scripts/dump_val_logits.py --runs-root "$RUNS/layer05" --run-id "$r" --split val --split train
  [ -f "$RUNS/layer08/$r/population_study.json" ] || python scripts/run_population_study.py --run-dir "$d" --out-root "$RUNS/layer08" > /dev/null
  [ -f "$RUNS/layer08_fixed_n/$r/population_study_fixed_n.json" ] || python scripts/run_population_study_fixed_n.py --run-dir "$d" --out-root "$RUNS/layer08_fixed_n" > /dev/null
  echo "done $r $(date -u +%FT%TZ)"
done
echo "L8_MORE_DONE"
