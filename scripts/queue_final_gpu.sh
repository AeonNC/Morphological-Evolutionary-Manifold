#!/usr/bin/env bash
# Final GPU queue, 2026-11-27 (pre-registered, docs/DECISIONS.md 2026-11-27):
#   Task 4  augmentation-only arm: EfficientNet-B0 + HED-light colour augmentation, raw images, seeds 42/43/44 (val only)
#   Task 5  Layer 14 leakage study: C-NMC fold_0+fold_1, patient-grouped vs cell-random 5-fold CV, EfficientNet-B0 s42
#   Task 8a full test suite at the pinned commit
# Usage (notebook cell, after Drive is mounted):
#   !setsid nohup bash /content/mem_cur/scripts/queue_final_gpu.sh <commit> > /content/final_gpu.log 2>&1 < /dev/null &
# Waits for queue_vit_seeds.sh to finish first (shares the MLL23 cache). Rerunnable: finished runs are skipped,
# partial runs are renamed zz_cut_* and redone. Never touches any test partition.
set -u
SHA=${1:?usage: queue_final_gpu.sh <commit>}
URL=https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
DATA=/content/mll23_data; CACHE=/content/mll23_cache
C=/content/mem_l14
ts () { date -u +%FT%TZ; }
[ -f "$LOCK" ] || { echo "Drive not mounted or lock missing: $LOCK"; exit 1; }
nvidia-smi -L || { echo "No GPU attached; refusing to train"; exit 1; }

echo "=== 0. waiting for queue_vit_seeds.sh $(ts)"
while pgrep -f "queue_vit_seeds.sh" >/dev/null; do sleep 60; done
echo "ViT queue finished $(ts)"

[ -d $C ] || git clone -q -b phase1-2-rebuild $URL $C
git -C $C fetch -q origin phase1-2-rebuild && git -C $C checkout -q "$SHA" || { echo "commit $SHA missing"; exit 1; }
echo "code $(git -C $C rev-parse --short HEAD)"
pip -q install gudhi typer >/dev/null 2>&1

run () {  # run_id runs_root lock data cache extra...
  local id=$1 rr=$2 lk=$3 dr=$4 cd=$5; shift 5
  if [ -f "$rr/$id/val_metrics.json" ]; then echo "skip $id"; return 0; fi
  [ -d "$rr/$id" ] && mv "$rr/$id" "$rr/zz_cut_${id}_$(date -u +%Y%m%dT%H%MZ)"
  echo "=== $id $(ts)"
  (cd $C && python scripts/run_cell_classifier.py --run-id $id --lock "$lk" --data-root "$dr" --runs-root "$rr" \
     --epochs 15 --batch-size 64 --workers 1 --cache-dir "$cd" --backbone efficientnet_b0 "$@") || echo "FAILED $id"
}

echo "=== 4. augmentation-only arm (HED-light) $(ts)"
[ "$(find $DATA -type f 2>/dev/null | wc -l)" -ge 41000 ] || { echo "MLL23 data missing (run queue_vit_seeds.sh first)"; exit 1; }
mkdir -p $R/layer06_stain
for s in 42 43 44; do
  run mll23_efficientnet_b0_s${s}_aug_hed_light $R/layer06_stain "$LOCK" $DATA $CACHE --seed $s --stain-aug hed_light
done

echo "=== 5. Layer 14 leakage study (C-NMC) $(ts)"
Z=$(ls /content/drive/MyDrive/"PKG - C-NMC 2019.zip" /content/drive/MyDrive/MEM/Datasets/"PKG - C-NMC 2019.zip" 2>/dev/null | head -1)
W=/content/cnmc
if [ ! -d "$W" ]; then
  [ -n "$Z" ] || { echo "C-NMC zip not found on Drive: stopping"; exit 1; }
  mkdir -p $W && unzip -q -n "$Z" -x '__MACOSX/*' -d $W
fi
CNMC=$(dirname "$(find $W -type d -name C-NMC_training_data | head -1)")
echo "cnmc root: $CNMC"
L14=$R/layer14_leakage; mkdir -p $L14/locks
(cd $C && python scripts/build_cnmc_cv_locks.py --base-lock $R/layer13_cnmc/cnmc_patient_lock.json --out-dir $L14/locks) \
  > /content/l14_locks.log 2>&1 || { tail -5 /content/l14_locks.log; echo "LOCKS FAILED: stopping"; exit 1; }
grep -c membership_hash $L14/locks/cv_locks_summary.json
for k in 0 1 2 3 4; do
  for arm in grouped leaky; do
    run cnmc_${arm}_f${k}_s42 $L14 $L14/locks/cnmc_${arm}_f${k}.json "$CNMC" /content/cnmc_cache_${arm}_f${k} --seed 42
    rm -rf /content/cnmc_cache_${arm}_f${k}   # ~1 GB each; rebuilt from the lock if ever needed
  done
done

echo "=== summary (val only) $(ts)"
(cd $C && python - <<PY
import json, statistics as st
from pathlib import Path
R = Path("$R")
def ba(p):
    f = p / "val_metrics.json"
    return json.loads(f.read_text())["balanced_accuracy"] if f.exists() else None
out = {"note": "Validation only (DECISIONS 2026-11-27). No test partition read."}
aug = {s: ba(R / "layer06_stain" / f"mll23_efficientnet_b0_s{s}_aug_hed_light") for s in (42, 43, 44)}
out["aug_hed_light"] = aug
for arm in ("grouped", "leaky"):
    v = {k: ba(R / "layer14_leakage" / f"cnmc_{arm}_f{k}_s42") for k in range(5)}
    x = [y for y in v.values() if y is not None]
    out[f"cnmc_{arm}"] = {"folds": v, "mean": st.mean(x) if x else None, "sd": st.stdev(x) if len(x) > 1 else None}
p = R / "layer14_leakage" / "final_gpu_summary_val.json"; p.write_text(json.dumps(out, indent=1)); print(p.read_text())
PY
)

echo "=== 8a. full test suite at $(git -C $C rev-parse --short HEAD) $(ts)"
(cd $C && python -m pip -q install -e . >/dev/null 2>&1; python -m pytest -q -p no:cacheprovider 2>&1 | tail -4 \
  | tee $R/final_test_suite_$(git -C $C rev-parse --short HEAD).txt)
echo "FINAL_GPU_DONE $(ts)"
