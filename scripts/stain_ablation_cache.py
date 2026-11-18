"""Stain-normalised copies of the MLL23 uint8 caches for the objective-1 ablation (Research Use Only).

Pre-registered in docs/DECISIONS.md (2026-11-18 16:45 UTC). Reads the raw train/val caches built
from hash-verified originals by `run_cell_classifier.py` and writes normalised copies with the same
file names and index, so the frozen training code trains on them unchanged:

    python scripts/stain_ablation_cache.py --method reinhard --raw-cache /content/mll23_cache \
        --out-cache /content/cache_reinhard --lock-hash 461df949abcd

The reference is fitted on 500 training images only (seed 42); validation pixels never influence it.
Images that cannot be normalised (too few stained pixels) keep raw pixels and are counted.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

log = logging.getLogger("stain_ablation")
IO = 255.0  # transmitted light intensity
BETA = 0.15  # OD threshold for background
ALPHA = 1.0  # percentile for robust extreme angles


# ---------------- Reinhard (LAB mean/std matching, float LAB: no uint8 overflow) ----------------
def _lab(rgb_u8: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _rgb(lab: np.ndarray) -> np.ndarray:
    import cv2
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def reinhard_fit(imgs: np.ndarray) -> Dict:
    stats = np.array([[_lab(im).reshape(-1, 3).mean(0), _lab(im).reshape(-1, 3).std(0)] for im in imgs])
    return {"mean": stats[:, 0].mean(0).tolist(), "std": stats[:, 1].mean(0).tolist()}


def reinhard_tf(im: np.ndarray, ref: Dict) -> Tuple[np.ndarray, bool]:
    lab = _lab(im)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0)
    if np.any(s < 1e-3):
        return im, False
    out = (lab - m) / s * np.array(ref["std"]) + np.array(ref["mean"])
    return _rgb(out), True


# ---------------- Macenko (per-image stain vectors; Macenko et al. 2009) ----------------
def _od(im: np.ndarray) -> np.ndarray:
    return -np.log((im.reshape(-1, 3).astype(np.float64) + 1.0) / IO)


def macenko_vectors(im: np.ndarray, min_px: int = 200):
    """Stain matrix (3x2, unit columns, fixed order) and 99th-percentile concentrations, or None."""
    od = _od(im)
    odh = od[(od > BETA).all(1)]
    if len(odh) < min_px:
        return None
    _, v = np.linalg.eigh(np.cov(odh.T))
    plane = v[:, [1, 2]]  # two largest eigenvectors
    plane = plane * np.sign(plane[0:1, :] + 1e-12)  # make first components positive
    proj = odh @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, ALPHA), np.percentile(phi, 100 - ALPHA)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)  # consistent column order
    he = he / np.linalg.norm(he, axis=0, keepdims=True)
    c = np.linalg.lstsq(he, od.T, rcond=None)[0]
    return he, np.percentile(c, 99, axis=1)


def macenko_fit(imgs: np.ndarray) -> Dict:
    hs, cs = [], []
    for im in imgs:
        r = macenko_vectors(im)
        if r is not None:
            hs.append(r[0]); cs.append(r[1])
    if not hs:
        raise SystemExit("Macenko fit failed: no reference image had enough stained pixels")
    he = np.median(np.stack(hs), 0)
    he = he / np.linalg.norm(he, axis=0, keepdims=True)
    return {"stain_matrix": he.tolist(), "max_c": np.median(np.stack(cs), 0).tolist(), "n_fit_used": len(hs)}


def macenko_tf(im: np.ndarray, ref: Dict) -> Tuple[np.ndarray, bool]:
    r = macenko_vectors(im)
    if r is None:
        return im, False
    he, maxc = r
    if np.any(maxc <= 1e-6):
        return im, False
    c = np.linalg.lstsq(he, _od(im).T, rcond=None)[0]
    c = c * (np.array(ref["max_c"]) / maxc)[:, None]
    out = IO * np.exp(-(np.array(ref["stain_matrix"]) @ c)) - 1.0
    return np.clip(np.rint(out.T.reshape(im.shape)), 0, 255).astype(np.uint8), True


METHODS = {"reinhard": (reinhard_fit, reinhard_tf), "macenko": (macenko_fit, macenko_tf)}
_REF: Dict = {}
_TF = None


def _init(method: str, ref: Dict) -> None:
    global _REF, _TF
    _REF, _TF = ref, METHODS[method][1]


def _work(args):
    src, dst, lo, hi = args
    a = np.load(src, mmap_mode="r")
    b = np.load(dst, mmap_mode="r+")
    ok = 0
    for i in range(lo, hi):
        b[i], good = _TF(np.asarray(a[i]), _REF)
        ok += good
    b.flush()
    return ok


def normalise_cache(src: Path, dst: Path, method: str, ref: Dict, workers: int) -> Dict:
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    a = np.load(src, mmap_mode="r")
    tmp = dst.with_suffix(".partial.npy")
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=a.shape).flush()
    n = a.shape[0]
    chunks = [(str(src), str(tmp), i, min(i + 512, n)) for i in range(0, n, 512)]
    with Pool(workers, initializer=_init, initargs=(method, ref)) as p:
        ok = sum(p.map(_work, chunks))
    tmp.rename(dst)
    shutil.copy(src.with_suffix(".index.json"), dst.with_suffix(".index.json"))
    return {"n": int(n), "normalised": int(ok), "kept_raw": int(n - ok)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sorted(METHODS), required=True)
    ap.add_argument("--raw-cache", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--lock-hash", required=True, help="first 12 chars of the membership hash (cache file prefix)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    raw, out = Path(a.raw_cache), Path(a.out_cache)
    out.mkdir(parents=True, exist_ok=True)
    tr = raw / f"{a.lock_hash}_train_{a.size}.npy"
    va = raw / f"{a.lock_hash}_val_{a.size}.npy"
    for p in (tr, va):
        if not p.exists():
            raise SystemExit(f"raw cache missing: {p} (build it with run_cell_classifier.py first)")
    train = np.load(tr, mmap_mode="r")
    idx = np.sort(np.random.default_rng(a.seed).choice(len(train), size=min(a.n_fit, len(train)), replace=False))
    ref = METHODS[a.method][0](np.asarray(train[idx]))  # training images only
    log.info("fitted %s on %d training images", a.method, len(idx))
    rep = {"method": a.method, "fit_split": "train", "fit_n": int(len(idx)), "fit_seed": a.seed, "reference": ref,
           "protocol": "docs/DECISIONS.md 2026-11-18 16:45 UTC", "splits": {}}
    for sp, p in (("train", tr), ("val", va)):
        rep["splits"][sp] = normalise_cache(p, out / p.name, a.method, ref, a.workers)
        log.info("%s %s", sp, rep["splits"][sp])
    (out / f"stain_{a.method}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "reference"}, indent=1))


if __name__ == "__main__":
    main()
