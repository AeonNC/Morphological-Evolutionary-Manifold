"""Archive MEM project artefacts from Google Drive into the Git repo, then free Drive space.

Research Use Only. Not validated for clinical diagnosis.

Why: Drive quota is needed for other academic work. Everything under MyDrive/MEM except
datasets is archived to Git (large binaries through Git LFS), verified byte-for-byte from a
fresh clone, and only then removed from Drive.

Scope
  archived : MyDrive/MEM/** except Datasets/ and cache/
  excluded : Datasets/ (raw datasets, stay in Drive) and cache/ (preprocessed dataset images,
             dataset-derived, rebuildable, never pushed to GitHub)

Subcommands (run in this order, each is a separate, approved Colab step)
  inventory  hash every in-scope Drive file -> manifest JSON (read-only on Drive)
  stage      copy the manifest's files into <repo>/archive/drive_mem/ and set up LFS tracking
  verify     re-hash files in a FRESH clone (LFS pulled) against the manifest -> verify report
  delete     remove archived files from Drive; refuses unless the verify report passed
             for the same manifest. Files under --keep are left in Drive.

Fail-closed: any hash mismatch, missing file or manifest mismatch stops before deletion.
Deleting on a mounted Drive moves files to Drive trash; space is freed only once trash is emptied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
from fnmatch import fnmatch
import sys
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("archive_drive")

EXCLUDED_TOP = {"Datasets", "cache"}
LFS_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy", ".zip", ".pkl", ".h5", ".onnx"}
LFS_SIZE_BYTES = 50 * 1024 * 1024  # anything larger goes to LFS regardless of extension
ARCHIVE_SUBDIR = Path("archive/drive_mem")


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def manifest_digest(manifest: dict) -> str:
    body = json.dumps(manifest["files"], sort_keys=True).encode()
    return hashlib.sha256(body).hexdigest()


def in_scope(rel: Path) -> bool:
    return bool(rel.parts) and rel.parts[0] not in EXCLUDED_TOP


def cmd_inventory(a: argparse.Namespace) -> int:
    src = Path(a.src)
    if not src.is_dir():
        log.error("source %s not found (is Drive mounted?)", src)
        return 2
    files, excluded = [], {}
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if not in_scope(rel):
            top = rel.parts[0]
            excluded.setdefault(top, [0, 0])
            excluded[top][0] += 1
            excluded[top][1] += p.stat().st_size
            continue
        size = p.stat().st_size
        files.append({"path": rel.as_posix(), "bytes": size, "sha256": sha256(p),
                      "lfs": p.suffix.lower() in LFS_EXTS or size > LFS_SIZE_BYTES})
        if len(files) % 100 == 0:
            log.info("hashed %d files", len(files))
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "source": str(src),
                "excluded_top_level": {k: {"files": v[0], "bytes": v[1]} for k, v in excluded.items()},
                "files": files}
    manifest["files_digest"] = manifest_digest(manifest)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).write_text(json.dumps(manifest, indent=1))
    tot = sum(f["bytes"] for f in files)
    lfs = [f for f in files if f["lfs"]]
    print(f"IN SCOPE : {len(files)} files, {tot/1e9:.2f} GB "
          f"({len(lfs)} via LFS, {sum(f['bytes'] for f in lfs)/1e9:.2f} GB)")
    for k, v in manifest["excluded_top_level"].items():
        print(f"EXCLUDED : {k}/ {v['files']} files, {v['bytes']/1e9:.2f} GB")
    print(f"manifest -> {a.manifest} (digest {manifest['files_digest'][:12]})")
    return 0


def cmd_stage(a: argparse.Namespace) -> int:
    src, repo = Path(a.src), Path(a.repo)
    m = json.loads(Path(a.manifest).read_text())
    dst_root = repo / ARCHIVE_SUBDIR
    lfs_paths = []
    for f in m["files"]:
        s, d = src / f["path"], dst_root / f["path"]
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        if f["lfs"]:
            lfs_paths.append((ARCHIVE_SUBDIR / f["path"]).as_posix())
    # Exact-path LFS rules so nothing outside the archive changes behaviour.
    ga = repo / ".gitattributes"
    existing = ga.read_text().splitlines() if ga.exists() else []
    rules = [f"/{p.replace(' ', '[[:space:]]')} filter=lfs diff=lfs merge=lfs -text" for p in lfs_paths]
    ga.write_text("\n".join(existing + [r for r in rules if r not in existing]) + "\n")
    shutil.copy2(a.manifest, dst_root / "ARCHIVE_MANIFEST.json")
    print(f"staged {len(m['files'])} files into {dst_root} ({len(lfs_paths)} LFS)")
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    m = json.loads(Path(a.manifest).read_text())
    if manifest_digest(m) != m["files_digest"]:
        log.error("manifest digest mismatch; manifest was edited")
        return 2
    root = Path(a.clone) / ARCHIVE_SUBDIR
    bad = []
    for f in m["files"]:
        p = root / f["path"]
        if not p.is_file():
            bad.append((f["path"], "missing"))
        elif p.stat().st_size != f["bytes"]:
            bad.append((f["path"], "size (LFS pointer not pulled?)"))
        elif sha256(p) != f["sha256"]:
            bad.append((f["path"], "sha256"))
    report = {"verified_utc": datetime.now(timezone.utc).isoformat(), "clone": str(a.clone),
              "files_digest": m["files_digest"], "checked": len(m["files"]),
              "failures": bad, "passed": not bad}
    Path(a.report).write_text(json.dumps(report, indent=1))
    print(("PASS" if not bad else "FAIL") + f": {len(m['files'])-len(bad)}/{len(m['files'])} match")
    for p, why in bad[:20]:
        print("  ", why, p)
    return 0 if not bad else 1


def cmd_delete(a: argparse.Namespace) -> int:
    src = Path(a.src)
    m = json.loads(Path(a.manifest).read_text())
    r = json.loads(Path(a.report).read_text())
    if not (r.get("passed") and r.get("files_digest") == m["files_digest"] == manifest_digest(m)):
        log.error("verify report missing/failed or for a different manifest; nothing deleted")
        return 2
    keep = {k.strip("/") for k in a.keep}
    removed, kept, changed = 0, [], []
    for f in m["files"]:
        if f["path"] in keep:
            kept.append(f["path"])
            continue
        if a.only and not any(fnmatch(f["path"], g) for g in a.only):
            continue
        p = src / f["path"]
        if not p.exists():
            continue
        if p.stat().st_size != f["bytes"]:  # file changed after archiving: do not delete
            changed.append(f["path"])
            continue
        if a.execute:
            p.unlink()
        removed += 1
    if a.delete_cache and (src / "cache").exists() and a.execute:
        shutil.rmtree(src / "cache")
    if a.execute:  # prune now-empty folders (not Datasets)
        for d in sorted((x for x in src.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            rel = d.relative_to(src)
            if in_scope(rel) and not any(d.iterdir()):
                d.rmdir()
    mode = "DELETED" if a.execute else "WOULD DELETE (dry run)"
    print(f"{mode}: {removed} files; kept {len(kept)}; skipped {len(changed)} changed since archive")
    print(f"cache/: {'deleted' if a.delete_cache and a.execute else 'would be deleted' if a.delete_cache else 'left'}")
    for p in kept:
        print("  kept", p)
    for p in changed:
        print("  CHANGED, not deleted:", p)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "stage", "delete"):
        s = sub.add_parser(name)
        s.add_argument("--src", default="/content/drive/MyDrive/MEM")
        s.add_argument("--manifest", required=True)
    sub.choices["stage"].add_argument("--repo", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--clone", required=True)
    v.add_argument("--report", required=True)
    d = sub.choices["delete"]
    d.add_argument("--report", required=True)
    d.add_argument("--keep", nargs="*", default=[], help="manifest paths to leave in Drive")
    d.add_argument("--only", nargs="*", default=[],
                   help="delete only manifest paths matching these globs, e.g. '*/last_checkpoint.pt'")
    d.add_argument("--delete-cache", action="store_true")
    d.add_argument("--execute", action="store_true", help="without this, dry run only")
    a = ap.parse_args()
    return {"inventory": cmd_inventory, "stage": cmd_stage, "verify": cmd_verify,
            "delete": cmd_delete}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
