"""Non-circular run finalization (Stage 9).

The contract requires a documented finalization order that avoids
circular hashing:

    1. Save primary artifacts.
    2. Build report inputs.
    3. Generate reports.
    4. Finalize run manifest.
    5. Create an artifact inventory covering a defined NONCIRCULAR file
       set (never including the inventory file itself, and never
       including a verification record that does not exist yet).
    6. Verify, and write a SEPARATE verification record referencing the
       inventory's own hash (computed from the inventory file on disk,
       after step 5 — the verification record is never folded back into
       the inventory).

Each artifact's own hash is computed over its *other* content, never
over itself: ``RunManifest.manifest_hash`` and
``VerificationRecord.record_hash`` are both frozen by hashing every
field except the hash field itself, the same pattern. This guarantees
no artifact's hash depends on a value that is not yet fixed when the
hash is computed.

IMPORTANT: hashes here detect CHANGE relative to a trusted baseline
captured at finalization time. They do NOT authenticate a directory
against an adversary who can rewrite files on disk after the fact —
anyone with write access to ``run_dir`` can simply regenerate every
hash to match a tampered file. This is tamper-*detection* for accidental
or process drift, not a cryptographic guarantee against a malicious
actor with filesystem access.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from mem.governance.artifact_inventory import ArtifactInventory, compute_file_hash
from mem.governance.run_manifest import RunManifest
from mem.reporting.release_gate import ReleaseGateVerifier

VERIFICATION_RECORD_SCHEMA_VERSION = 1


class FinalizationOrderError(RuntimeError):
    """Raised when a finalization step is attempted out of order."""


@dataclass
class VerificationRecord:
    """A record of the finalization gate's own verdict, SEPARATE from the
    artifact inventory it references. Never embed this record's own hash
    inside the inventory it points at — that would be circular."""

    schema_version: int = VERIFICATION_RECORD_SCHEMA_VERSION
    run_id: str = ""
    verified_at: str = ""
    inventory_relative_path: str = "artifact_inventory.json"
    inventory_hash: str = ""
    gate_status: str = ""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    record_hash: str = ""  # frozen last; excludes itself when computed

    def compute_record_hash(self) -> str:
        data = asdict(self)
        data.pop("record_hash", None)
        canonical = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def finalize(self) -> None:
        self.record_hash = self.compute_record_hash()

    def verify_integrity(self) -> bool:
        if not self.record_hash:
            return False
        return self.compute_record_hash() == self.record_hash

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str), encoding="utf-8")
        return path


class FinalizationPipeline:
    """Drives the six-step finalization order for one run directory.

    The caller is responsible for steps 1-3 (saving primary artifacts,
    assembling report context, and actually writing report files) before
    calling :meth:`finalize_manifest_and_verify`, which performs steps
    4-6 in order and refuses to run them out of sequence.
    """

    def __init__(self, run_dir: Path, run_manifest: RunManifest) -> None:
        self.run_dir = Path(run_dir)
        self.run_manifest = run_manifest
        self._manifest_finalized = False
        self._inventory_path: Optional[Path] = None

    def finalize_manifest_and_verify(
        self, noncircular_file_set: List[str]
    ) -> VerificationRecord:
        """Steps 4-6. ``noncircular_file_set`` must list every artifact
        the inventory should cover, as paths relative to ``run_dir``. It
        MUST NOT include ``artifact_inventory.json`` or
        ``verification_record.json`` — both are rejected explicitly,
        since neither exists (or is final) yet at inventory-build time."""
        for forbidden in ("artifact_inventory.json", "verification_record.json"):
            if forbidden in noncircular_file_set:
                raise FinalizationOrderError(
                    f"{forbidden!r} cannot be included in its own inventory's "
                    "file set — this is exactly the circular-hashing risk "
                    "the contract prohibits."
                )

        # Step 4: finalize run manifest (freezes manifest_hash, excluding
        # the hash field itself) and persist it.
        self.run_manifest.finalize()
        manifest_path = self.run_dir / "run_manifest.json"
        self.run_manifest.save(manifest_path)
        self._manifest_finalized = True

        # Step 5: build the artifact inventory over the declared,
        # noncircular file set (run_manifest.json is itself a valid,
        # already-finalized member of this set).
        inventory = ArtifactInventory(
            run_dir=self.run_dir,
            run_id=self.run_manifest.run_id,
            config_hash=self.run_manifest.resolved_config_hash,
        )
        for relative_path in noncircular_file_set:
            inventory.add_artifact(
                relative_path=relative_path,
                artifact_type="report" if relative_path.endswith((".md", ".html")) else "data",
                producing_module="FinalizationPipeline",
            )
        inventory_path = inventory.save()
        self._inventory_path = inventory_path

        # Step 6: verify, then write a SEPARATE verification record
        # referencing the inventory's own on-disk hash. This record is
        # never added back into the inventory it describes.
        gate_report = ReleaseGateVerifier(self.run_dir).verify()
        inventory_hash = compute_file_hash(inventory_path)

        record = VerificationRecord(
            run_id=self.run_manifest.run_id,
            verified_at=datetime.now(timezone.utc).isoformat(),
            inventory_relative_path=str(inventory_path.relative_to(self.run_dir)),
            inventory_hash=inventory_hash,
            gate_status=gate_report["status"],
            errors=gate_report["errors"],
            warnings=gate_report["warnings"],
        )
        record.finalize()
        record.save(self.run_dir / "verification_record.json")
        return record

    @staticmethod
    def load_and_verify(run_dir: Path) -> Dict[str, Any]:
        """Re-check a previously finalized run: does the verification
        record's own hash still match, and does the inventory hash it
        references still match the inventory file on disk? This detects
        drift relative to the trusted baseline captured at finalization
        time — it does not defend against a motivated attacker who
        rewrites every file consistently."""
        run_dir = Path(run_dir)
        record_path = run_dir / "verification_record.json"
        if not record_path.exists():
            return {"ok": False, "reason": "verification_record.json not found"}

        data = json.loads(record_path.read_text(encoding="utf-8"))
        record = VerificationRecord(**data)
        if not record.verify_integrity():
            return {"ok": False, "reason": "verification_record.json hash mismatch (tampered)"}

        inventory_path = run_dir / record.inventory_relative_path
        if not inventory_path.exists():
            return {"ok": False, "reason": "referenced artifact_inventory.json missing"}

        actual_inventory_hash = compute_file_hash(inventory_path)
        if actual_inventory_hash != record.inventory_hash:
            return {
                "ok": False,
                "reason": "artifact_inventory.json hash no longer matches verification record",
            }

        # Cascade one level further: do the individual artifacts the
        # inventory lists still match the hashes it recorded for them?
        from mem.governance.artifact_inventory import ArtifactInventory, ArtifactRecord

        inv_data = json.loads(inventory_path.read_text(encoding="utf-8"))
        inventory = ArtifactInventory(
            run_dir=run_dir,
            run_id=inv_data.get("run_id", ""),
            config_hash=inv_data.get("config_hash", ""),
        )
        inventory.artifacts = [ArtifactRecord(**a) for a in inv_data.get("artifacts", [])]
        artifact_integrity = inventory.verify_integrity()
        if not artifact_integrity["all_passed"]:
            return {
                "ok": False,
                "reason": "one or more inventoried artifacts changed since finalization",
                "artifact_errors": artifact_integrity["errors"],
            }

        return {"ok": True, "gate_status": record.gate_status}
