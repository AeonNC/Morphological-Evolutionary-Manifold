"""Near-duplicate candidate search for large image sets (GPU if available).

Same signals and preprocessing as scripts/ncc_pairs.py and
scripts/hash_archive_images.py, so thresholds calibrated on TXL-PBC carry
over: 32x32 grey, letterbox-trimmed, Gaussian blur 1, z-normalised NCC; plus
64-bit dHash. All pairs are compared in chunks (no O(n^2) memory).

Output (JSON): every pair with NCC >= --report-ncc or dHash <= --report-dhash,
for calibration by visual review. Candidates are NOT duplicates until
adjudicated.

Usage:
  python scripts/near_duplicates_gpu.py OUT.json ZIP [ZIP ...] [--prefix P]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile

import numpy as np
from PIL import Image, ImageFilter

POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def vec_and_dhash(data: bytes):
    im = Image.open(io.BytesIO(data)).convert("L")
    a = np.asarray(im)
    rows = np.where(a.std(1) > 3)[0]
    cols = np.where(a.std(0) > 3)[0]
    if len(rows) > 10 and len(cols) > 10:
        im = im.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
    v = np.asarray(im.resize((32, 32), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1)), dtype=np.float32).ravel()
    v = (v - v.mean()) / (v.std() + 1e-6)
    g = np.asarray(Image.open(io.BytesIO(data)).convert("RGB").convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    d = int("".join("1" if b else "0" for b in bits), 2)
    return v / np.sqrt(len(v)), d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--report-ncc", type=float, default=0.90)
    ap.add_argument("--report-dhash", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1024)
    a = ap.parse_args(argv)
    t0 = time.time()
    names, vecs, dh = [], [], []
    for zp in a.zips:
        with zipfile.ZipFile(zp) as z:
            for n in sorted(z.namelist()):
                if n.startswith(a.prefix) and n.lower().endswith(EXTS) and "__MACOSX" not in n \
                        and not n.rsplit("/", 1)[-1].startswith("._"):
                    v, d = vec_and_dhash(z.read(n))
                    names.append(f"{zp.rsplit('/', 1)[-1]}::{n}")
                    vecs.append(v)
                    dh.append(d)
    V = np.stack(vecs).astype(np.float32)
    D = np.array(dh, dtype=np.uint64)
    n = len(names)
    print(f"{n} images vectorised in {time.time() - t0:.0f}s", flush=True)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        Vt = torch.from_numpy(V).to(dev)
    except ImportError:
        torch, dev, Vt = None, "numpy", None
    pairs = {}
    hist = np.zeros(20, dtype=np.int64)  # NCC histogram bins over [0.8, 1.0]
    for i0 in range(0, n, a.chunk):
        i1 = min(n, i0 + a.chunk)
        if torch is not None:
            S = (Vt[i0:i1] @ Vt[i0:].T).float().cpu().numpy()
        else:
            S = V[i0:i1] @ V[i0:].T
        for li in range(i1 - i0):
            S[li, : li + 1] = -1  # upper triangle only
        h, _ = np.histogram(S[S >= 0.8], bins=20, range=(0.8, 1.0))
        hist += h
        ii, jj = np.nonzero(S >= a.report_ncc)
        for li, lj in zip(ii, jj):
            pairs[(i0 + li, i0 + lj)] = {"ncc": float(S[li, lj])}
        # dHash within chunk rows vs all later
        x = D[i0:i1, None] ^ D[None, i0:]
        # byte-table popcount: ~2 bytes/pair instead of unpackbits' 64 (that OOM-killed a 41k run)
        ham = POPCOUNT8[x.view(np.uint8)].reshape(x.shape[0], x.shape[1], 8).sum(2, dtype=np.uint8)
        del x
        for li in range(i1 - i0):
            ham[li, : li + 1] = 99
        ii, jj = np.nonzero(ham <= a.report_dhash)
        for li, lj in zip(ii, jj):
            pairs.setdefault((i0 + li, i0 + lj), {})["dhash"] = int(ham[li, lj])
        print(f"rows {i1}/{n}  candidates {len(pairs)}  {time.time() - t0:.0f}s", flush=True)
    out = {"n_images": n, "device": dev, "report_ncc": a.report_ncc, "report_dhash": a.report_dhash,
           "ncc_hist_0.8_1.0_bins20": hist.tolist(), "seconds": round(time.time() - t0, 1),
           "pairs": [{"a": names[i], "b": names[j], **v} for (i, j), v in sorted(pairs.items())]}
    json.dump(out, open(a.out, "w"))
    print(json.dumps({k: v for k, v in out.items() if k != "pairs"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
