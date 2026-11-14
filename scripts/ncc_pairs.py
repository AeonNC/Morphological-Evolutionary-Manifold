"""All-pairs normalized cross-correlation of downscaled grayscale images.

Near-duplicate *verification* signal (tolerant of recolouring, rescaling and
uniform letterbox borders; not of large crops/shifts). Reads images directly
from a zip archive.

Usage: python -I scripts/ncc_pairs.py ARCHIVE.zip MEMBER_PREFIX OUT.json
"""
import zipfile, io, json, sys, numpy as np
from PIL import Image, ImageFilter
zp, prefix, out = sys.argv[1], sys.argv[2], sys.argv[3]
z = zipfile.ZipFile(zp)
names = sorted(n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith('.png'))
V = []
for n in names:
    im = Image.open(io.BytesIO(z.read(n))).convert('L')
    # trim uniform letterbox borders
    a = np.asarray(im); rows = np.where(a.std(1) > 3)[0]; cols = np.where(a.std(0) > 3)[0]
    if len(rows) > 10 and len(cols) > 10: im = im.crop((cols[0], rows[0], cols[-1]+1, rows[-1]+1))
    v = np.asarray(im.resize((32, 32), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1)), dtype=np.float32).ravel()
    v = (v - v.mean()) / (v.std() + 1e-6); V.append(v / np.sqrt(len(v)))
V = np.stack(V); S = V @ V.T
iu = np.triu_indices(len(names), 1); s = S[iu]
hist = {f">={t}": int((s >= t).sum()) for t in (0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80)}
pairs = [(float(S[i, j]), names[i].split('/', 3)[3], names[j].split('/', 3)[3]) for i, j in zip(*iu) if S[i, j] >= 0.80]
json.dump({"hist": hist, "pairs": sorted(pairs, reverse=True)}, open(out, 'w'))
print(hist)
