"""Sample near-duplicate candidate pairs per score band and render a labelled montage
for visual calibration. Also prints band counts, dHash-only counts and cross-class counts.

Usage: python scripts/near_dup_montage.py NEAR.json ZIP_DIR OUT.jpg [--bands 0.99,1.01 0.97,0.99 ...]
       [--per-band 4] [--seed 0] [--cross-class-only]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


def label(name: str) -> str:
    return name.split("::", 1)[1].split("/")[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("near")
    ap.add_argument("zip_dir")
    ap.add_argument("out")
    ap.add_argument("--bands", nargs="+", default=["0.99,1.01", "0.97,0.99", "0.95,0.97", "0.93,0.95", "0.90,0.93"])
    ap.add_argument("--per-band", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cross-class-only", action="store_true")
    ap.add_argument("--dhash-only", action="store_true", help="sample pairs flagged by dHash<=k but NCC below 0.90")
    a = ap.parse_args(argv)
    d = json.load(open(a.near))
    pairs = d["pairs"]
    cross = [p for p in pairs if label(p["a"]) != label(p["b"])]
    stats = {"n_pairs": len(pairs), "cross_class": len(cross),
             "dhash_only": sum(1 for p in pairs if "ncc" not in p),
             "bands": {}}
    for b in a.bands:
        lo, hi = map(float, b.split(","))
        inb = [p for p in pairs if lo <= p.get("ncc", -1) < hi]
        stats["bands"][b] = {"n": len(inb), "cross_class": sum(label(p["a"]) != label(p["b"]) for p in inb),
                             "top_class_pairs": Counter(tuple(sorted((label(p["a"]), label(p["b"])))) for p in inb).most_common(4)}
    print(json.dumps(stats, indent=1, default=str))
    rng = random.Random(a.seed)
    rows = []
    if a.dhash_only:
        pool = [p for p in pairs if "ncc" not in p]
        rows = [("dHash-only", p) for p in rng.sample(pool, min(a.per_band * 2, len(pool)))]
    else:
        for b in a.bands:
            lo, hi = map(float, b.split(","))
            pool = [p for p in (cross if a.cross_class_only else pairs) if lo <= p.get("ncc", -1) < hi]
            rows += [(b, p) for p in rng.sample(pool, min(a.per_band, len(pool)))]
    zips = {}
    S = 150
    m = Image.new("RGB", (2 * S + 260, len(rows) * (S + 6)), "white")
    dr = ImageDraw.Draw(m)
    for i, (b, p) in enumerate(rows):
        for j, key in enumerate((p["a"], p["b"])):
            zn, member = key.split("::", 1)
            z = zips.setdefault(zn, zipfile.ZipFile(Path(a.zip_dir) / zn))
            im = Image.open(io.BytesIO(z.read(member))).convert("RGB").resize((S, S))
            m.paste(im, (j * (S + 4), i * (S + 6)))
        dr.text((2 * S + 14, i * (S + 6) + 10),
                f"#{i + 1} band {b}\nncc {p.get('ncc', 'n/a')}\ndhash {p.get('dhash', 'n/a')}\n"
                f"{label(p['a'])}\n{label(p['b'])}", fill="black")
    m.save(a.out, quality=85)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
