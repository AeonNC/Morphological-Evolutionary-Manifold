#!/usr/bin/env bash
# Runs after finalize_pipeline.sh: results tables + app tuning (post_finalize.py), then the deferred
# Layer 08 extras (moved after the headline results to save wall-clock time; Layer 08 does not feed
# model selection). Usage: bash after_finalize.sh REPO RUNS QUEUE_LOG L08_SCRIPT
set -u
REPO=$1; RUNS=$2; QLOG=$3; L08=$4
until grep -q FINALIZE_DONE "$QLOG" 2>/dev/null; do sleep 60; done
echo "=== post_finalize $(date -u +%FT%TZ) commit $(git -C "$REPO" rev-parse --short HEAD)"
cd "$REPO" && python scripts/post_finalize.py --runs "$RUNS" || echo "POST_FINALIZE_FAILED"
echo "=== deferred Layer 08 $(date -u +%FT%TZ)"
bash "$L08" /content/mem_cur "$RUNS" none
echo "AFTER_FINALIZE_DONE $(date -u +%FT%TZ)"
