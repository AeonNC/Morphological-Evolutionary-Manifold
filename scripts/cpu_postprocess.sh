#!/usr/bin/env bash
# CPU-only post-processing while the Colab GPU quota is exhausted.
# Does NOT train, does NOT run model selection, does NOT touch the locked test.
# Steps: MLL23 download (MD5) -> uint8 cache (lock-verified) -> CPU reproduction check on
# EfficientNet-B0 s42 -> val/train dumps + calibration for finished runs that lack them ->
# ladder bootstrap CIs -> Layer 08 on extra embeddings.
# Prerequisite: Drive mounted at /content/drive (a person approves the OAuth prompt).
# Usage (Colab): ( setsid nohup bash /content/mem_cur/scripts/cpu_postprocess.sh > /content/cpu_post.log 2>&1 < /dev/null & )
set -eu
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
L5=$R/layer05; L7=$R/layer07
[ -f "$LOCK" ] || { echo "Drive not mounted or lock missing: $LOCK"; exit 1; }
cd /content/mem_cur
echo "=== cpu_postprocess $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
pip -q install gudhi

mkdir -p /content/mll23_zips /content/mll23_data
( cd /content/mll23_zips && python - <<'EOF'
import json, subprocess, hashlib
reg = json.load(open('/content/mem_cur/configs/data/source_registry/mll23_zenodo.json'))
names = list(reg['file_md5_from_record'])
procs = [subprocess.Popen(['wget', '-q', '-c', '-O', n, f'https://zenodo.org/records/14277609/files/{n}?download=1']) for n in names]
for p in procs:
    p.wait()
bad = [n for n in names if hashlib.md5(open(n, 'rb').read()).hexdigest() != reg['file_md5_from_record'][n]]
if bad:
    raise SystemExit(f'MD5 mismatch: {bad}')
print(f'{len(names)}/{len(names)} MD5 OK', flush=True)
EOF
)
for z in /content/mll23_zips/*.zip; do unzip -q -n "$z" -x '__MACOSX/*' -d /content/mll23_data; done
echo "extracted: $(find /content/mll23_data -type f | wc -l) files"

python - <<'EOF'
import sys
sys.path.insert(0, "src")
from pathlib import Path
from mem.detection.membership_lock import MembershipLock
from mem.data.locked_image_dataset import LockedImageDataset, build_uint8_cache
lock = MembershipLock.load(Path("/content/drive/MyDrive/MEM/runs/layer02/mll23/mll23_membership_lock.json"))
lock.verify(require_approval=True)
names = sorted({m["label"] for m in lock.members.values()})
mapping = {n: i for i, n in enumerate(names)}
for sp in ("train", "val"):
    out = Path(f"/content/mll23_cache/{lock.membership_hash[:12]}_{sp}_224.npy")
    if not out.exists():
        build_uint8_cache(LockedImageDataset(lock, sp, Path("/content/mll23_data"), mapping), out, 224)
    print("cache", out, flush=True)
EOF

# CPU (fp32) reproduction check against a GPU (AMP) run; written to a scratch dir so the
# existing GPU dump on Drive is not overwritten.
echo "=== cpu verify $(date -u +%FT%TZ)"
python - <<'EOF'
import sys, json
sys.path.insert(0, "src")
from pathlib import Path
from mem.training.dump_outputs import dump_run_outputs
import shutil
src = Path("/content/drive/MyDrive/MEM/runs/layer05/mll23_efficientnet_b0_s42")
scratch = Path("/content/cpu_verify/mll23_efficientnet_b0_s42")
scratch.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and not f.name.startswith("outputs_"):
        shutil.copy2(f, scratch / f.name)
if (src / "checkpoints").is_dir() and not (scratch / "checkpoints").exists():
    shutil.copytree(src / "checkpoints", scratch / "checkpoints")
dump_run_outputs(scratch, "val", repo_root=Path("."))
c = json.load(open(scratch / "outputs_val.json"))["reproduction_check"]
print("CPU_VERIFY", c, flush=True)
EOF

for r in mll23_vit_small_gla_supcon_s42 mll23_efficientnet_b0_s43; do
  [ -f "$L5/$r/val_metrics.json" ] || { echo "skip $r (not finished)"; continue; }
  [ -f "$L5/$r/outputs_val.npz" ] || python scripts/dump_val_logits.py --runs-root "$L5" --run-id "$r" --split val
  [ -f "$L7/$r/calibration.json" ] || python scripts/run_calibration.py --runs-root "$L5" --run-id "$r" --out-root "$L7"
  echo "dumped+calibrated $r $(date -u +%FT%TZ)"
done

echo "=== ladder CIs $(date -u +%FT%TZ)"
args=""
for r in mll23_resnet50_s42 mll23_efficientnet_b0_s42 mll23_vit_small_s42 mll23_vit_small_gla_s42 mll23_vit_small_gla_supcon_s42; do
  [ -f "$L5/$r/outputs_val.npz" ] && args="$args --run $r"
done
python scripts/run_bootstrap_ci.py --runs-root "$L5" --out "$L7/bootstrap_ci_ladder.json" $args \
  --pair mll23_efficientnet_b0_s42:mll23_resnet50_s42 --pair mll23_vit_small_gla_s42:mll23_vit_small_s42 \
  --pair mll23_vit_small_gla_supcon_s42:mll23_vit_small_gla_s42

echo "=== layer08 more $(date -u +%FT%TZ)"
bash scripts/queue_layer08_more.sh /content/mem_cur $R none || echo "L8_MORE_FAILED"
echo "CPU_POST_DONE $(date -u +%FT%TZ)"
