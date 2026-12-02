#!/usr/bin/env bash
# Resume after the 2026-11-27 Drive-sync loss (DECISIONS 2026-11-29). Fresh Colab T4, Drive mounted.
#   !setsid nohup bash /content/mem_final/scripts/queue_resume_gpu.sh <commit> > /content/resume_gpu.log 2>&1 < /dev/null &
# Root cause of the loss (inference): every epoch rewrote last_checkpoint.pt (optimizer state included) on the Drive
# FUSE mount; the upload queue fell behind and the runtime died before it drained, so files after ~16:24 UTC never
# reached Drive. Fix here: every run writes to local disk (/content/runs_local); after it finishes, only the small
# result files and best_checkpoint.pt are copied to Drive and fsynced. Order: task 4, task 5, summary, test suite,
# then the three ViT runs whose artefacts were lost (their val numbers are already recorded from the live log).
set -u
SHA=${1:?usage: queue_resume_gpu.sh <commit>}
URL=https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
DATA=/content/mll23_data; CACHE=/content/mll23_cache
L=/content/runs_local
F=/content/mem; C=/content/mem_l14; FROZEN=39199d4
ts () { date -u +%FT%TZ; }
# 2026-11-29: three copies of this queue ran at once (launch cells re-run) and destroyed each other's runs.
# Only one copy may run per runtime; a second launch exits immediately.
exec 9>/content/.queue_resume_gpu.lock
flock -n 9 || { echo "ANOTHER COPY OF THIS QUEUE IS ALREADY RUNNING: not starting a second one"; exit 1; }
[ -f "$LOCK" ] || { echo "Drive not mounted or lock missing: $LOCK"; exit 1; }
nvidia-smi -L || { echo "No GPU attached; refusing to train"; exit 1; }

echo "=== 0. code $(ts)"
[ -d $F ] || { git clone -q -b phase1-2-rebuild $URL $F && git -C $F checkout -q $FROZEN; }
[ "$(git -C $F rev-parse --short=7 HEAD)" = "$FROZEN" ] || { echo "$F is not at $FROZEN"; exit 1; }
[ -d $C ] || git clone -q -b phase1-2-rebuild $URL $C
git -C $C fetch -q origin phase1-2-rebuild && git -C $C checkout -q "$SHA" || { echo "commit $SHA missing"; exit 1; }
echo "frozen $(git -C $F rev-parse --short HEAD) | current $(git -C $C rev-parse --short HEAD)"
pip -q install gudhi typer >/dev/null 2>&1

sync_run () {  # local_dir drive_dir : copy small results + best checkpoint, fsync, verify sizes
  local src=$1 dst=$2
  python - "$src" "$dst" <<'PY' || return 1
import os, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
files = [p for p in src.rglob("*") if p.is_file() and p.name != "last_checkpoint.pt"]
for p in files:
    q = dst / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, q)
    with open(q, "rb+") as fh: os.fsync(fh.fileno())
bad = [str(p) for p in files if (dst / p.relative_to(src)).stat().st_size != p.stat().st_size]
if bad: raise SystemExit(f"size mismatch {bad}")
print(f"SYNCED {dst.name}: {len(files)} files")
PY
}

run () {  # code_dir layer run_id lock data cache extra...
  local code=$1 layer=$2 id=$3 lk=$4 dr=$5 cd=$6; shift 6
  local loc=$L/$layer drv=$R/$layer
  if [ -f "$drv/$id/val_metrics.json" ]; then echo "skip $id (on Drive)"; return 0; fi
  [ -d "$drv/$id" ] && mv "$drv/$id" "$drv/zz_unsynced_${id}_$(date -u +%Y%m%dT%H%MZ)"
  if [ ! -f "$loc/$id/val_metrics.json" ]; then
    [ -d "$loc/$id" ] && rm -rf "$loc/$id"
    mkdir -p $loc
    echo "=== $id $(ts) code $(git -C $code rev-parse --short HEAD)"
    (cd $code && python scripts/run_cell_classifier.py --run-id $id --lock "$lk" --data-root "$dr" --runs-root "$loc" \
       --epochs 15 --batch-size 64 --workers 1 --cache-dir "$cd" "$@") || { echo "FAILED $id"; return 1; }
  fi
  sync_run "$loc/$id" "$drv/$id" || echo "SYNC FAILED $id"
}

echo "=== 1. MLL23 (Zenodo, MD5-checked) $(ts)"
if [ "$(find $DATA -type f 2>/dev/null | wc -l)" -lt 41000 ]; then
  mkdir -p /content/mll23_zips $DATA && cd /content/mll23_zips
  python - <<'PY' || { echo "MLL23 download/MD5 FAILED: stopping"; exit 1; }
import json, subprocess, hashlib
reg = json.load(open('/content/mem_l14/configs/data/source_registry/mll23_zenodo.json'))
names = list(reg['file_md5_from_record'])
import os
# 2026-11-29: `wget -c -O` appended retried transfers to the same file (sizes ~2x Content-Length), so every MD5
# failed. Use curl with real byte-range resume, and on a mismatch delete the file and fetch it once more.
def md5(n):
    h = hashlib.md5()
    with open(n, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def fetch(ns):
    ps = [subprocess.Popen(['curl', '-sSL', '--retry', '8', '--retry-all-errors', '--retry-delay', '5', '-C', '-',
                            '-o', n, f'https://zenodo.org/records/14277609/files/{n}?download=1']) for n in ns]
    for p in ps: p.wait()
fetch(names)
bad = [n for n in names if md5(n) != reg['file_md5_from_record'][n]]
if bad:
    print('retrying from scratch:', bad)
    for n in bad: os.remove(n)
    fetch(bad)
    bad = [n for n in bad if md5(n) != reg['file_md5_from_record'][n]]
if bad: raise SystemExit(f'MD5 mismatch: {bad}')
print(f'{len(names)}/{len(names)} MD5 OK')
PY
  for z in /content/mll23_zips/*.zip; do unzip -q -n "$z" -x '__MACOSX/*' -d $DATA; done
fi
echo "files: $(find $DATA -type f | wc -l)"
echo "=== 2. uint8 cache (frozen code) $(ts)"
mkdir -p $CACHE
(cd $F && PYTHONPATH=src python - <<PY) || { echo "CACHE FAILED: stopping"; exit 1; }
from pathlib import Path
import json
from mem.detection.membership_lock import MembershipLock
from mem.data.locked_image_dataset import LockedImageDataset, build_uint8_cache
lock = MembershipLock.load(Path("$LOCK"))
mapping = json.loads(Path("$R/layer05/mll23_efficientnet_b0_s42/label_mapping.json").read_text())["mapping"]
for sp in ("train", "val"):   # never "test"
    cp = Path("$CACHE") / f"{lock.membership_hash[:12]}_{sp}_224.npy"
    if not cp.exists():
        build_uint8_cache(LockedImageDataset(lock, sp, Path("$DATA"), mapping), cp, 224)
    print(sp, cp)
PY

if [ "${ONLY_VIT:-0}" != 1 ]; then   # ONLY_VIT=1: skip tasks 4/5/summary/suite (2026-12-02 resume)
echo "=== 4. augmentation-only arm (HED-light) $(ts)"
for s in 42 43 44; do
  run $C layer06_stain mll23_efficientnet_b0_s${s}_aug_hed_light "$LOCK" $DATA $CACHE --backbone efficientnet_b0 --seed $s --stain-aug hed_light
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
LL=$L/layer14_leakage/locks; mkdir -p $LL
(cd $C && python scripts/build_cnmc_cv_locks.py --base-lock $R/layer13_cnmc/cnmc_patient_lock.json --out-dir $LL) \
  > /content/l14_locks.log 2>&1 || { tail -5 /content/l14_locks.log; echo "LOCKS FAILED: stopping"; exit 1; }
sync_run $LL $R/layer14_leakage/locks || echo "SYNC FAILED locks"
for k in 0 1 2 3 4; do
  for arm in grouped leaky; do
    run $C layer14_leakage cnmc_${arm}_f${k}_s42 $LL/cnmc_${arm}_f${k}.json "$CNMC" /content/cnmc_cache_${arm}_f${k} --backbone efficientnet_b0 --seed 42
    rm -rf /content/cnmc_cache_${arm}_f${k}
  done
done

echo "=== summary (val only) $(ts)"
mkdir -p $L/summary
(cd $C && python - <<PY
import json, statistics as st
from pathlib import Path
L = Path("$L")
def ba(p):
    f = p / "val_metrics.json"
    return json.loads(f.read_text())["balanced_accuracy"] if f.exists() else None
out = {"note": "Validation only (DECISIONS 2026-11-27, 2026-11-29). No test partition read.",
       "aug_hed_light": {s: ba(L / "layer06_stain" / f"mll23_efficientnet_b0_s{s}_aug_hed_light") for s in (42, 43, 44)}}
for arm in ("grouped", "leaky"):
    v = {k: ba(L / "layer14_leakage" / f"cnmc_{arm}_f{k}_s42") for k in range(5)}
    x = [y for y in v.values() if y is not None]
    out[f"cnmc_{arm}"] = {"folds": v, "mean": st.mean(x) if x else None, "sd": st.stdev(x) if len(x) > 1 else None}
out["cv_locks"] = json.loads((L / "layer14_leakage/locks/cv_locks_summary.json").read_text())
p = L / "summary" / "final_gpu_summary_val.json"; p.write_text(json.dumps(out, indent=1)); print(p.read_text())
PY
)
sync_run $L/summary $R/layer14_leakage/summary || echo "SYNC FAILED summary"

echo "=== 8a. full test suite at $(git -C $C rev-parse --short HEAD) $(ts)"
mkdir -p $L/suite
(cd $C && python -m pip -q install -e . >/dev/null 2>&1; python -m pytest -q -p no:cacheprovider 2>&1 | tail -4 \
  | tee $L/suite/final_test_suite_$(git -C $C rev-parse --short HEAD).txt)
sync_run $L/suite $R/test_suites || echo "SYNC FAILED suite"
echo "TASKS_4_5_DONE $(ts)"
fi

echo "=== 9. ViT reruns for lost artefacts (frozen code; seed-variance reporting only) $(ts)"
for pair in "vit_small_gla 43" "vit_small 44" "vit_small_gla 44"; do
  set -- $pair; v=$1; s=$2; extra="--backbone vit_small"; [ $v = vit_small_gla ] && extra="$extra --gla"
  run $F layer05 mll23_${v}_s${s} "$LOCK" $DATA $CACHE $extra --seed $s
done
echo "RESUME_GPU_DONE $(ts)"
