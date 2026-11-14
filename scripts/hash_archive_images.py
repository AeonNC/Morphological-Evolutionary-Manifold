"""Hash every image inside a dataset archive without extracting it.

For each image member: file SHA-256 (integrity), canonical decoded-RGB pixel
SHA-256 (pixel-identical content across encodings), a 64-bit difference hash
(near-duplicate *candidates* only), size and mode. Output: one JSON line per
image, plus a ``.meta.json`` with the archive's own SHA-256 and the script's.

Limitations: pixel hashes do not detect resized/cropped duplicates; dHash
proximity only nominates candidates, which need adjudication.

Usage:
    python -I scripts/hash_archive_images.py ARCHIVE.zip OUT.jsonl [--prefix P]

Requires only numpy and Pillow. Never writes into the archive.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
MAX_PIXELS = 50_000_000  # decode limit; larger images are recorded as errors
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(rgb: np.ndarray) -> str:
    """64-bit difference hash of a decoded RGB image (hex)."""
    g = Image.fromarray(rgb).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hash_member(data: bytes) -> dict:
    out = {"file_sha256": hashlib.sha256(data).hexdigest(), "n_bytes": len(data)}
    with Image.open(io.BytesIO(data)) as im:
        out["mode"] = im.mode
        out["width"], out["height"] = im.size
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h = hashlib.sha256()
    h.update(f"{rgb.shape[0]}x{rgb.shape[1]}x3|".encode())
    h.update(np.ascontiguousarray(rgb).tobytes())
    out["pixel_sha256"] = h.hexdigest()
    out["dhash64"] = dhash64(rgb)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--prefix", default="", help="only members under this path prefix")
    args = ap.parse_args(argv)
    if args.out.exists():
        print(f"refusing to overwrite {args.out}", file=sys.stderr)
        return 2
    t0 = time.time()
    n_ok = n_err = 0
    tmp = args.out.with_suffix(args.out.suffix + ".partial")
    with zipfile.ZipFile(args.archive) as z, open(tmp, "w") as f:
        members = sorted(
            m for m in z.namelist()
            if m.startswith(args.prefix) and m.lower().endswith(IMAGE_EXTS)
            and "__MACOSX" not in m and not m.rsplit("/", 1)[-1].startswith("._")
        )
        for m in members:
            rec = {"member": m}
            try:
                rec.update(hash_member(z.read(m)))
                n_ok += 1
            except Exception as exc:  # recorded, never silently dropped
                rec["error"] = f"{type(exc).__name__}: {exc}"
                n_err += 1
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    tmp.rename(args.out)
    meta = {
        "archive": args.archive.name,
        "archive_sha256": _sha256_file(args.archive),
        "prefix": args.prefix,
        "n_images": n_ok, "n_errors": n_err,
        "script_sha256": _sha256_file(Path(__file__)),
        "numpy": np.__version__, "pillow": Image.__version__,
        "python": sys.version.split()[0],
        "seconds": round(time.time() - t0, 1),
        "out_sha256": _sha256_file(args.out),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
