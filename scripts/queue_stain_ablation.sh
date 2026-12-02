#!/usr/bin/env bash
# Objective-1 stain-normalisation ablation on a fresh Colab GPU VM (pre-registered, DECISIONS 2026-11-18 16:45 UTC).
# Prerequisite (a person): mount Drive. Then:  !bash /content/mem_cur/scripts/queue_stain_ablation.sh
# Runs under setsid from the notebook; log /content/stain.log. Finished steps are skipped on rerun.
set -u
REPO_URL=https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
DATA=/content/mll23_data; RAW=/content/mll23_cache
[ -f "$LOCK" ] || { echo "Drive not mounted or lock missing: $LOCK"; exit 1; }
nvidia-smi -L || { echo "No GPU attached"; exit 1; }
[ -d /content/mem ] || { git clone -q -b phase1-2-rebuild $REPO_URL /content/mem && git -C /content/mem checkout -q 39199d4; }
[ -d /content/mem_cur ] || git clone -q -b phase1-2-rebuild $REPO_URL /content/mem_cur
pip -q install gudhi typer >/dev/null 2>&1

echo "=== 1. MLL23 (Zenodo, MD5-checked) $(date -u +%FT%TZ)"
if [ "$(find $DATA -type f 2>/dev/null | wc -l)" -lt 41000 ]; then
  mkdir -p /content/mll23_zips $DATA && cd /content/mll23_zips
  python - <<'PY'
import json, subprocess, hashlib
reg = json.load(open('/content/mem_cur/configs/data/source_registry/mll23_zenodo.json'))
names = list(reg['file_md5_from_record'])
for p in [subprocess.Popen(['wget', '-q', '-c', '-O', n, f'https://zenodo.org/records/14277609/files/{n}?download=1']) for n in names]:
    p.wait()
bad = [n for n in names if hashlib.md5(open(n, 'rb').read()).hexdigest() != reg['file_md5_from_record'][n]]
if bad: raise SystemExit(f'MD5 mismatch: {bad}')
print('18/18 MD5 OK')
PY
  for z in /content/mll23_zips/*.zip; do unzip -q -n "$z" -x '__MACOSX/*' -d $DATA; done
fi
echo "files: $(find $DATA -type f | wc -l)"

echo "=== 2. raw uint8 cache (frozen code, hash-verified) $(date -u +%FT%TZ)"
mkdir -p $RAW
H=$(cd /content/mem && PYTHONPATH=src python -c "from pathlib import Path;from mem.detection.membership_lock import MembershipLock as M;print(M.load(Path('$LOCK')).membership_hash[:12])")
cd /content/mem && PYTHONPATH=src python - <<PY
from pathlib import Path
import json
from mem.detection.membership_lock import MembershipLock
from mem.data.locked_image_dataset import LockedImageDataset, build_uint8_cache
lock = MembershipLock.load(Path("$LOCK"))
mapping = json.loads(Path("$R/layer05/mll23_efficientnet_b0_s42/label_mapping.json").read_text())["mapping"]
for sp in ("train", "val"):
    cp = Path("$RAW") / f"{lock.membership_hash[:12]}_{sp}_224.npy"
    if not cp.exists():
        build_uint8_cache(LockedImageDataset(lock, sp, Path("$DATA"), mapping), cp, 224)
    print(sp, cp)
PY
[ -f $RAW/${H}_val_224.npy ] || { echo "RAW CACHE FAILED: stopping"; exit 1; }

echo "=== 4. ablation arms $(date -u +%FT%TZ)"
for s in 42 43 44; do
  for m in reinhard macenko; do
    [ $s = 43 ] && [ ! -f /content/suite_done ] && { cd /content/mem_cur && python -m pip -q install -e . >/dev/null 2>&1; python -m pytest -q -p no:cacheprovider 2>&1 | tail -3 | tee $R/stain_ablation_test_suite.txt; touch /content/suite_done; }
    C=/content/cache_$m
    [ -f "$C/${H}_val_224.npy" ] || (cd /content/mem_cur && PYTHONPATH=src python scripts/stain_ablation_cache.py --method $m \
        --raw-cache $RAW --out-cache $C --lock-hash $H --workers 2) || { echo "CACHE FAILED $m"; continue; }
    mkdir -p $R/layer06_stain && cp -n $C/stain_$m.json $R/layer06_stain/ 2>/dev/null
    id=mll23_efficientnet_b0_s${s}_stain_${m}
    if [ -f "$R/layer06_stain/$id/val_metrics.json" ]; then echo "skip $id"; continue; fi
    echo "=== $id $(date -u +%FT%TZ)"
    cd /content/mem && python scripts/run_cell_classifier.py --run-id $id --lock "$LOCK" --data-root $DATA \
      --runs-root $R/layer06_stain --epochs 15 --batch-size 64 --workers 1 --cache-dir $C --backbone efficientnet_b0 --seed $s \
      || echo "FAILED $id"
  done
done
if [ ! -f /content/suite_done ]; then
echo "=== 5. full test suite, current code $(date -u +%FT%TZ)"
cd /content/mem_cur && python -m pip -q install -e . >/dev/null 2>&1; python -m pytest -q -p no:cacheprovider 2>&1 | tail -3 | tee $R/stain_ablation_test_suite.txt

touch /content/suite_done
fi
echo "STAIN_DONE $(date -u +%FT%TZ)"
