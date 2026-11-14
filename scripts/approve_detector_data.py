"""Record a HUMAN approval of a detector membership lock and its source registry.

Run this yourself after reviewing the lock summary, the duplicate adjudication
and the source registry. The hash you pass must be the one you reviewed; if the
lock has changed since, approval is refused.

  python scripts/approve_detector_data.py \
      --lock configs/data/locks/txl_pbc_membership_lock.json \
      --source configs/data/source_registry/txl_pbc.json \
      --membership-hash <hash you reviewed> \
      --approved-by "Full Name" --evidence "what you reviewed / where the decision is recorded"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mem.detection.membership_lock import MembershipLock  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", required=True, type=Path)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--membership-hash", required=True)
    ap.add_argument("--approved-by", required=True)
    ap.add_argument("--evidence", required=True)
    a = ap.parse_args(argv)
    lock = MembershipLock.load(a.lock)
    print(json.dumps({"counts": lock.counts(), "excluded": lock.excluded, "membership_hash": lock.membership_hash}, indent=1))
    lock.record_approval(approved_by=a.approved_by, approved_membership_hash=a.membership_hash, evidence=a.evidence)
    src = json.loads(a.source.read_text())
    if src.get("archive_sha256") != lock.archive_sha256:
        raise SystemExit("Source registry archive hash does not match the lock's archive")
    src.update(approval_status="APPROVED", approved_by=a.approved_by.strip(),
               approved_at=datetime.now(timezone.utc).isoformat(), approval_evidence=a.evidence.strip())
    lock.save(a.lock, overwrite=True)
    a.source.write_text(json.dumps(src, indent=2) + "\n")
    print(f"Approved by {a.approved_by!r}: {lock.membership_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
