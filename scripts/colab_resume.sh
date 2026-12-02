#!/usr/bin/env bash
# Resume the MEM pipeline on a FRESH Colab GPU VM (after a disconnect / quota reset).
# Prerequisite (only a person can do it): mount Drive in a notebook cell:
#     from google.colab import drive; drive.mount('/content/drive')
# Then, in one cell:   !bash /content/mem_resume/scripts/colab_resume.sh
# after cloning:       !git clone -q -b phase1-2-rebuild https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git /content/mem_resume
# Everything long runs under setsid, so notebook interrupts cannot kill it. Logs: /content/resume_*.log
set -eu
REPO_URL=https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git
R=/content/drive/MyDrive/MEM/runs
LOCK=$R/layer02/mll23/mll23_membership_lock.json
[ -f "$LOCK" ] || { echo "Drive not mounted or lock missing: $LOCK"; exit 1; }
nvidia-smi -L || { echo "No GPU attached; refusing to start GPU queues"; exit 1; }
pip -q install gudhi

# 1. Frozen ladder code (39199d4) for seed runs, current code for everything else.
[ -d /content/mem ] || { git clone -q -b phase1-2-rebuild $REPO_URL /content/mem && git -C /content/mem checkout -q 39199d4; }
[ -d /content/mem_cur ] || git clone -q -b phase1-2-rebuild $REPO_URL /content/mem_cur

# 2. MLL23 from Zenodo (record 14277609 v1), MD5-checked against the committed source registry.
mkdir -p /content/mll23_zips /content/mll23_data
cd /content/mll23_zips
python - <<'EOF'
import json, subprocess
reg = json.load(open('/content/mem_cur/configs/data/source_registry/mll23_zenodo.json'))
names = list(reg['file_md5_from_record'])
procs = [subprocess.Popen(['wget', '-q', '-c', '-O', n, f'https://zenodo.org/records/14277609/files/{n}?download=1'])
         for n in names]
for p in procs:
    p.wait()
import hashlib
bad = [n for n in names if hashlib.md5(open(n, 'rb').read()).hexdigest() != reg['file_md5_from_record'][n]]
if bad:
    raise SystemExit(f'MD5 mismatch: {bad}')
print('18/18 MD5 OK')
EOF
for z in /content/mll23_zips/*.zip; do unzip -q -n "$z" -x '__MACOSX/*' -d /content/mll23_data; done
echo "extracted: $(find /content/mll23_data -type f | wc -l) files"
# (Lock-membership + per-file SHA-256 are re-verified when run_cell_classifier rebuilds the uint8 cache.)

# 3. GPU queue: seeds (frozen code), then target-excluded run + Layer 09 v2, then post-processing, then locked test.
cd /content/mem_cur
cp scripts/queue_seeds.sh /content/queue_seeds.sh
( setsid nohup bash -c "
  bash /content/queue_seeds.sh /content/mem $LOCK /content/mll23_data $R/layer05 /content/mll23_cache none ;
  bash scripts/queue_layer09_excluded.sh /content/mem_cur $LOCK /content/mll23_data $R /content/mll23_cache none ;
  bash scripts/queue_layer08_more.sh /content/mem_cur $R none ;
  bash scripts/finalize_pipeline.sh /content/mem_cur $R none
" > /content/resume_queue.log 2>&1 < /dev/null & )
echo "queued; follow /content/resume_queue.log"
