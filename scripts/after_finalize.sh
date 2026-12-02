#!/usr/bin/env bash
# Runs after finalize_pipeline.sh: results tables + app tuning (post_finalize.py), then the deferred
# Layer 09 v2 (target-excluded run + rare-cell benchmark) and Layer 08 extras. Both were moved after
# the headline results because the Colab runtime limit (~3.5 h) may not cover everything; neither
# feeds model selection, calibration or the locked test.
# Usage: bash after_finalize.sh REPO RUNS QUEUE_LOG L09_SCRIPT L08_SCRIPT LOCK DATA CACHE
set -u
REPO=$1; RUNS=$2; QLOG=$3; L09=$4; L08=$5; LOCK=$6; DATA=$7; CACHE=$8
until grep -q FINALIZE_DONE "$QLOG" 2>/dev/null; do sleep 60; done
echo "=== post_finalize $(date -u +%FT%TZ) commit $(git -C "$REPO" rev-parse --short HEAD)"
cd "$REPO" && python scripts/post_finalize.py --runs "$RUNS" || echo "POST_FINALIZE_FAILED"
echo "=== deferred Layer 09 v2 $(date -u +%FT%TZ)"
cd /content/mem_cur && bash "$L09" /content/mem_cur "$LOCK" "$DATA" "$RUNS" "$CACHE" none
echo "=== deferred Layer 08 $(date -u +%FT%TZ)"
cd /content/mem_cur && bash "$L08" /content/mem_cur "$RUNS" none
echo "AFTER_FINALIZE_DONE $(date -u +%FT%TZ)"
