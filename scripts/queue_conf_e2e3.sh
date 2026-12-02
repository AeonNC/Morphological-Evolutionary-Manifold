#!/usr/bin/env bash
# Conference audit E2/E3 (pre-registered DECISIONS 2026-11-21). CPU only. Prerequisite: Drive mounted.
# Usage: bash scripts/queue_conf_e2e3.sh  (log to /content/e2e3.log)
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd); M=/content/drive/MyDrive/MEM; RUNS=$M/runs
W=/content/l13_data; mkdir -p "$W"
echo "=== start $(date -u +%FT%TZ) nproc $(nproc)"
if [ -z "$(find "$W" -type d -name RUNX1_RUNX1T1 | head -1)" ]; then
  for DS in "$M/datasets" "$M/Datasets"; do
    [ -d "$DS" ] || continue
    for z in "$DS"/*.zip; do
      unzip -l "$z" 2>/dev/null | grep -q RUNX1_RUNX1T1 || continue
      echo "unpack $z"; d="$W/$(basename "${z%.zip}")"; mkdir -p "$d" && unzip -q -n "$z" -x '__MACOSX/*' -d "$d"
    done
  done
fi
HELM=$(dirname "$(find "$W" -type d -name RUNX1_RUNX1T1 | head -1)"); HELM=${HELM%/data}
echo "helmholtz root: $HELM"
pip -q install opencv-python-headless >/dev/null 2>&1 || true
cd "$REPO" && python scripts/conf_e2e3_audit.py --helmholtz-root "$HELM" --flagged "$RUNS/layer13_aml/overlap_flagged.json" \
  --stain-refs "$RUNS/layer06_stain" --out "$RUNS/conf_e2e3" --workers "$(nproc)" || echo "E2E3 FAILED"
echo "E2E3_DONE $(date -u +%FT%TZ)"
