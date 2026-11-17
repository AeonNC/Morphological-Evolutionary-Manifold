#!/usr/bin/env bash
# Layer 13 (pre-registered 2026-11-17 19:00 UTC): patient-level leukaemia-suspicion validation.
# Usage: bash scripts/queue_layer13.sh REPO RUNS(=.../MEM/runs) DATASETS_DIR(=.../MEM/datasets)
# A) MLL-Helmholtz AML vs control with the frozen Layer 11 model.  B) C-NMC ALL vs normal, patient-disjoint.
set -u
REPO=$1; RUNS=$2; DS=$3
cd "$REPO"
W=/content/l13_data; mkdir -p "$W"
echo "=== unpack $(date -u +%FT%TZ)"
for z in "$DS"/*.zip; do
  d="$W/$(basename "${z%.zip}")"
  [ -d "$d" ] || { mkdir -p "$d" && unzip -q -n "$z" -x '__MACOSX/*' -d "$d"; }
  echo "unpacked $z -> $d"
done
HELM=$(dirname "$(find "$W" -type d -name RUNX1_RUNX1T1 | head -1)" 2>/dev/null); HELM=${HELM%/data}
CNMC=$(dirname "$(find "$W" -type d -name C-NMC_training_data | head -1)" 2>/dev/null)
echo "helmholtz root: ${HELM:-NOT FOUND} | cnmc root: ${CNMC:-NOT FOUND}"

if [ -n "${HELM:-}" ] && [ ! -f "$RUNS/layer13_aml/layer13_aml_patient_level.json" ]; then
  echo "=== 13A AML vs control $(date -u +%FT%TZ)"
  python scripts/run_patient_level_aml.py --helmholtz-root "$HELM" --config configs/app/review_assistant.yaml \
    --out "$RUNS/layer13_aml" || echo "13A FAILED"
fi

if [ -n "${CNMC:-}" ]; then
  L=$RUNS/layer13_cnmc/cnmc_patient_lock.json; ID=cnmc_efficientnet_b0_s42; L5=$RUNS/layer05
  [ -f "$L" ] || python scripts/build_cnmc_patient_lock.py --cnmc-root "$CNMC" --out "$L" || { echo "13B LOCK FAILED"; exit 1; }
  echo "=== 13B train $(date -u +%FT%TZ)"
  [ -f "$L5/$ID/val_metrics.json" ] || python scripts/run_cell_classifier.py --run-id $ID --lock "$L" --data-root "$CNMC" \
    --runs-root "$L5" --backbone efficientnet_b0 --epochs 15 --batch-size 64 --workers 1 --cache-dir /content/cnmc_cache --seed 42 \
    || { echo "13B TRAIN FAILED"; exit 1; }
  [ -f "$L5/$ID/outputs_val.npz" ] || python scripts/dump_val_logits.py --runs-root "$L5" --run-id $ID --split val
  [ -f "$RUNS/layer07/$ID/calibration.json" ] || python scripts/run_calibration.py --runs-root "$L5" --run-id $ID --out-root "$RUNS/layer07"
  python scripts/cnmc_patient_eval.py --run-dir "$L5/$ID" --lock "$L" --split val --calibration "$RUNS/layer07/$ID/calibration.json" \
    --out "$RUNS/layer13_cnmc/patient_eval_val.json"
  if [ ! -f "$L5/$ID/test_metrics.json" ]; then
    python scripts/run_locked_test.py --run-dir "$L5/$ID" --work-dir /content/cnmc_test_cache \
      --requested-by "AI assistant (Claude) under standing delegation from Nikhil S A" \
      --reason "Pre-registered Layer 13B (docs/DECISIONS.md 2026-11-17 19:00 UTC): official fold_2, evaluated once" \
      --calibration "$RUNS/layer07/$ID/calibration.json" || echo "13B TEST FAILED"
  fi
  python scripts/cnmc_patient_eval.py --run-dir "$L5/$ID" --lock "$L" --split test --calibration "$RUNS/layer07/$ID/calibration.json" \
    --out "$RUNS/layer13_cnmc/patient_eval_test.json"
fi
echo "L13_DONE $(date -u +%FT%TZ)"
