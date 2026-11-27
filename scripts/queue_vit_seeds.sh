#!/usr/bin/env bash
# Seed-variance runs for ViT-S and ViT-S+GLA (seeds 43/44), frozen ladder code 39199d4.
# Pre-registered: DECISIONS 2026-11-21 (seed-variance reporting only; model selection and the
# one-time locked test are NOT revisited; no test access happens here).
#
# Prerequisites (a person): Runtime -> T4 GPU; mount Drive; GH_TOKEN in Colab Secrets
# (fine-grained, read-only, this repo only) only while the repository is private.
# Launch from a notebook cell (see docs/HANDOFF.md, 2026-11-21) under setsid; log /content/vit_seeds.log.
# Rerunnable: finished runs (val_metrics.json present) are skipped; partial runs are renamed zz_cut_* and redone.
set -u
CLEAN_URL=https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git
# Token only if the repo is private; when it is public (e.g. 2026-11-27 session) GH_TOKEN may be unset.
if [ -n "${GH_TOKEN:-}" ]; then URL="https://x-access-token:${GH_TOKEN}@github.com/AeonNC/Morphological-Evolutionary-Manifold.git"; else URL=$CLEAN_URL; fi
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
DATA=/content/mll23_data; CACHE=/content/mll23_cache
FROZEN=39199d4
ts () { date -u +%FT%TZ; }

[ -f "$LOCK" ] || { echo "Drive not mounted or lock missing: $LOCK"; exit 1; }
nvidia-smi -L || { echo "No GPU attached; refusing to train"; exit 1; }

echo "=== 0. code $(ts)"
if [ ! -d /content/mem ]; then
  git clone -q -b phase1-2-rebuild "$URL" /content/mem || { echo "clone failed (token?)"; exit 1; }
  git -C /content/mem remote set-url origin "$CLEAN_URL"     # do not leave the token in .git/config
  git -C /content/mem checkout -q $FROZEN || { echo "frozen commit $FROZEN missing"; exit 1; }
fi
[ "$(git -C /content/mem rev-parse --short=7 HEAD)" = "$FROZEN" ] || { echo "/content/mem is not at $FROZEN"; exit 1; }
pip -q install gudhi typer >/dev/null 2>&1

echo "=== 1. MLL23 (Zenodo, MD5-checked) $(ts)"
if [ "$(find $DATA -type f 2>/dev/null | wc -l)" -lt 41000 ]; then
  mkdir -p /content/mll23_zips $DATA && cd /content/mll23_zips
  python - <<'PY'
import json, subprocess, hashlib
reg = json.load(open('/content/mem/configs/data/source_registry/mll23_zenodo.json'))
names = list(reg['file_md5_from_record'])
for p in [subprocess.Popen(['wget', '-q', '-c', '-O', n, f'https://zenodo.org/records/14277609/files/{n}?download=1']) for n in names]:
    p.wait()
bad = [n for n in names if hashlib.md5(open(n, 'rb').read()).hexdigest() != reg['file_md5_from_record'][n]]
if bad: raise SystemExit(f'MD5 mismatch: {bad}')
print(f'{len(names)}/{len(names)} MD5 OK')
PY
  [ $? -eq 0 ] || { echo "MLL23 download/MD5 FAILED: stopping"; exit 1; }
  for z in /content/mll23_zips/*.zip; do unzip -q -n "$z" -x '__MACOSX/*' -d $DATA; done
fi
echo "files: $(find $DATA -type f | wc -l)"

echo "=== 2. uint8 cache, single process, frozen code $(ts)"
mkdir -p $CACHE
cd /content/mem && PYTHONPATH=src python - <<PY || { echo "CACHE FAILED: stopping"; exit 1; }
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

echo "=== 3. training (frozen code) $(ts)"
for s in 43 44; do
  for v in vit_small vit_small_gla; do
    id=mll23_${v}_s${s}
    extra="--backbone vit_small"; [ $v = vit_small_gla ] && extra="$extra --gla"
    if [ -f "$R/layer05/$id/val_metrics.json" ]; then echo "skip $id"; continue; fi
    [ -d "$R/layer05/$id" ] && mv "$R/layer05/$id" "$R/layer05/zz_cut_${id}_$(date -u +%Y%m%dT%H%MZ)"
    echo "=== $id $(ts) commit $(git -C /content/mem rev-parse --short HEAD)"
    cd /content/mem && python scripts/run_cell_classifier.py --run-id $id --lock "$LOCK" --data-root $DATA \
      --runs-root $R/layer05 --epochs 15 --batch-size 64 --workers 1 --cache-dir $CACHE $extra --seed $s \
      || echo "FAILED $id"
  done
done

echo "=== 4. seed table (val only) $(ts)"
python - <<PY
import json, statistics as st
from pathlib import Path
R = Path("$R/layer05"); out = {}
for v in ("vit_small", "vit_small_gla", "efficientnet_b0", "resnet50"):
    vals = {}
    for s in (42, 43, 44):
        f = R / f"mll23_{v}_s{s}" / "val_metrics.json"
        if f.exists(): vals[s] = json.loads(f.read_text())["balanced_accuracy"]
    out[v] = {"val_balanced_accuracy": vals, "n_seeds": len(vals),
              "mean": st.mean(vals.values()) if vals else None,
              "sd": st.stdev(vals.values()) if len(vals) > 1 else None}
out["note"] = ("Seed-variance reporting only (DECISIONS 2026-11-21). Model selection (EfficientNet-B0) "
               "and the locked test are not revisited; no test data read.")
p = Path("$R/layer05/seed_table_val.json"); p.write_text(json.dumps(out, indent=1)); print(p.read_text())
PY
echo "VIT_SEEDS_DONE $(ts)"
