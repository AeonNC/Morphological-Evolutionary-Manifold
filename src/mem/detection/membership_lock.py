"""Record-level split membership lock for detector datasets.

``mem.governance.split_lock.SplitLock`` hashes configuration but stores no
record membership, so it cannot prove which images are in which partition.
This lock does: every accepted record, its partition and its file SHA-256,
plus every excluded record with a reason, and a ``membership_hash`` over all
of it (the hash excludes the approval block, which refers to it).

Approval is a separate, human-recorded step that names the exact
``membership_hash`` being approved; editing the membership afterwards
invalidates the approval. This detects accidental or unreviewed change. It
does not authenticate: anyone able to rewrite the file and the approval can
forge both, so the lock should be committed and its hash quoted in reports.

Research Use Only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

LOCK_SCHEMA_VERSION = 1
PARTITIONS = ("train", "val", "test")


class MembershipLockError(ValueError):
    """Raised when a membership lock is malformed, tampered or unapproved."""


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


@dataclass
class MembershipLock:
    dataset_name: str
    archive_sha256: str
    members: Dict[str, Dict[str, str]]  # record_id -> {"split", "file_sha256", "member"}
    excluded: Dict[str, Dict[str, str]] = field(default_factory=dict)  # record_id -> {"reason", ...}
    duplicate_groups: List[List[str]] = field(default_factory=list)
    method: Dict[str, object] = field(default_factory=dict)
    schema_version: int = LOCK_SCHEMA_VERSION
    membership_hash: str = ""
    approval: Optional[Dict[str, str]] = None

    # ── hashing ──────────────────────────────────────────────────────────
    def _hashed_payload(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "archive_sha256": self.archive_sha256,
            "members": self.members,
            "excluded": self.excluded,
            "duplicate_groups": self.duplicate_groups,
            "method": self.method,
        }

    def compute_hash(self) -> str:
        return hashlib.sha256(_canonical(self._hashed_payload()).encode()).hexdigest()

    def seal(self) -> "MembershipLock":
        self._check_structure()
        self.membership_hash = self.compute_hash()
        self.approval = None
        return self

    # ── checks ───────────────────────────────────────────────────────────
    def _check_structure(self) -> None:
        overlap = set(self.members) & set(self.excluded)
        if overlap:
            raise MembershipLockError(f"{len(overlap)} records are both members and excluded")
        bad = {r: m.get("split") for r, m in self.members.items() if m.get("split") not in PARTITIONS}
        if bad:
            raise MembershipLockError(f"Invalid partition for {len(bad)} records, e.g. {next(iter(bad.items()))}")
        for group in self.duplicate_groups:
            splits = {self.members[r]["split"] for r in group if r in self.members}
            if len(splits) > 1:
                raise MembershipLockError(f"Duplicate group spans partitions {sorted(splits)}: {group}")

    def verify(self, *, require_approval: bool = True) -> None:
        if self.schema_version != LOCK_SCHEMA_VERSION:
            raise MembershipLockError(f"Unknown lock schema_version {self.schema_version}")
        self._check_structure()
        actual = self.compute_hash()
        if not self.membership_hash or actual != self.membership_hash:
            raise MembershipLockError("membership_hash does not match lock contents (modified after sealing)")
        if require_approval:
            a = self.approval or {}
            if a.get("status") != "APPROVED":
                raise MembershipLockError("Lock has no recorded human approval")
            if a.get("approved_membership_hash") != self.membership_hash:
                raise MembershipLockError("Approval refers to a different membership_hash")
            if not a.get("approved_by") or not a.get("evidence"):
                raise MembershipLockError("Approval must name the approver and the evidence of the decision")

    def record_approval(self, *, approved_by: str, approved_membership_hash: str, evidence: str) -> None:
        """Record a human decision. The caller must pass the hash the human saw;
        a mismatch (lock changed since review) is refused."""
        self.verify(require_approval=False)
        if approved_membership_hash != self.membership_hash:
            raise MembershipLockError("Approved hash does not match this lock; re-review required")
        if not approved_by.strip() or not evidence.strip():
            raise MembershipLockError("approved_by and evidence are required")
        self.approval = {
            "status": "APPROVED",
            "approved_by": approved_by.strip(),
            "approved_membership_hash": approved_membership_hash,
            "evidence": evidence.strip(),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

    # ── access ───────────────────────────────────────────────────────────
    def ids(self, split: str) -> List[str]:
        if split not in PARTITIONS:
            raise MembershipLockError(f"Unknown partition {split!r}")
        return sorted(r for r, m in self.members.items() if m["split"] == split)

    def counts(self) -> Dict[str, int]:
        c = {p: len(self.ids(p)) for p in PARTITIONS}
        c["excluded"] = len(self.excluded)
        return c

    # ── io ───────────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        d = self._hashed_payload()
        d["membership_hash"] = self.membership_hash
        d["approval"] = self.approval
        return d

    def save(self, path: Path, *, overwrite: bool = False) -> None:
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing lock {path}")
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "MembershipLock":
        d = json.loads(Path(path).read_text())
        if d.get("schema_version") != LOCK_SCHEMA_VERSION:
            raise MembershipLockError(f"Unknown lock schema_version {d.get('schema_version')}")
        return cls(**d)
