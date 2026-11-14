"""MLL23 onboarding (run in Colab after the Zenodo download).

Steps (each fails closed; outputs go to OUT, normally on Drive):
 1. MD5 of each class zip vs configs/data/source_registry/mll23_zenodo.json.
 2. Per-image hashes of every zip (scripts/hash_archive_images.py).
 3. Near-duplicate candidates over all images (scripts/near_duplicates_gpu.py).
 4. Extract zips to DATA/<member path inside zip> (skipping __MACOSX).

Usage: python scripts/mll23_onboard.py ZIP_DIR OUT_DIR DATA_DIR
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main(zip_dir: str, out: str, data: str) -> int:
    zip_dir, out, data = Path(zip_dir), Path(out), Path(data)
    out.mkdir(parents=True, exist_ok=True)
    reg = json.loads((REPO / "configs/data/source_registry/mll23_zenodo.json").read_text())
    expected = reg["file_md5_from_record"]
    got = {}
    for name in sorted(expected):
        p = zip_dir / name
        got[name] = md5(p) if p.exists() else None
        print(name, got[name] == expected[name], flush=True)
    (out / "md5_check.json").write_text(json.dumps({"expected": expected, "got": got}, indent=1))
    bad = [n for n in expected if got[n] != expected[n]]
    if bad:
        print("MD5 MISMATCH / MISSING:", bad, flush=True)
        return 2
    hdir = out / "hashes"
    hdir.mkdir(exist_ok=True)
    for name in sorted(expected):
        o = hdir / (name.replace(".zip", "") + ".jsonl")
        if not o.exists():
            subprocess.run([sys.executable, "-I", str(REPO / "scripts/hash_archive_images.py"),
                            str(zip_dir / name), str(o)], check=True)
    nd = out / "near_dups.json"
    if not nd.exists():
        subprocess.run([sys.executable, str(REPO / "scripts/near_duplicates_gpu.py"), str(nd),
                        *[str(zip_dir / n) for n in sorted(expected)], "--report-ncc", "0.90",
                        "--report-dhash", "8"], check=True)
    for name in sorted(expected):
        with zipfile.ZipFile(zip_dir / name) as z:
            for m in z.namelist():
                if m.endswith("/") or "__MACOSX" in m or m.rsplit("/", 1)[-1].startswith("._"):
                    continue
                dest = data / m  # DATA/<member path>, which is what LockedImageDataset reads
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(m))
    print("ONBOARD_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:4]))
