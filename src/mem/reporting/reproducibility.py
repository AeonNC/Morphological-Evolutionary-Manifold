"""Re-export of the canonical run-manifest/artifact-freezing implementation.

``mem.reporting.reproducibility`` previously held a second, independent
``RunManifest`` class — unrelated to and incompatible with
:class:`mem.governance.run_manifest.RunManifest` — whose ``status`` field
was hardcoded ``"verified"`` at construction regardless of whether
anything had actually been checked, and whose ``freeze_artifacts()``
hashed files with no path-traversal guard and no persisted record of
which run produced them. This is the same "duplicate class, same name,
one of them fake" pattern already found and fixed for ``SplitLock``
(Stage 2), ``claim_linter`` (noted here), and ``calibration`` (Stage 5).

The real implementation has always lived in
:mod:`mem.governance.run_manifest` (``RunManifest``, with a frozen,
tamper-detecting ``manifest_hash``) and
:mod:`mem.governance.artifact_inventory` (``ArtifactInventory``, with
path-traversal guards and per-artifact SHA-256 + staleness checks). This
module now re-exports those so ``RunManifest`` means the same real class
everywhere, and provides ``freeze_artifacts`` as a thin, safe wrapper
over ``ArtifactInventory`` rather than the old ad hoc hashing loop.

``scripts/run_smoke_test.py`` imported the old fake ``RunManifest``;
its `.data["status"] == "verified"` fabricated-verification pattern is
flagged in ``docs/KNOWN_ISSUES.md`` as a Stage 9 finding. See
``docs/DECISIONS.md`` (Stage 9) for the full rationale.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from mem.governance.artifact_inventory import ArtifactInventory
from mem.governance.run_manifest import RunManifest

__all__ = ["RunManifest", "freeze_artifacts"]


def freeze_artifacts(artifact_paths: List[Path], run_manifest: RunManifest) -> ArtifactInventory:
    """Compute hashes for all final artifacts via the real, path-guarded
    :class:`ArtifactInventory`, and record them on ``run_manifest``.

    Unlike the removed ad hoc loop, this rejects any path that resolves
    outside the artifacts' common parent directory and never silently
    marks the run "verified" — that determination belongs to
    :class:`mem.reporting.release_gate.ReleaseGateVerifier`, not to this
    function.
    """
    if not artifact_paths:
        return ArtifactInventory(run_dir=Path("."), run_id=run_manifest.run_id)

    run_dir = Path(artifact_paths[0]).parent
    inventory = ArtifactInventory(run_dir=run_dir, run_id=run_manifest.run_id)
    for path in artifact_paths:
        path = Path(path)
        inventory.add_artifact(
            relative_path=path.name if path.parent == run_dir else str(path.relative_to(run_dir)),
            artifact_type="checkpoint",
            producing_module="freeze_artifacts",
        )
        record = inventory.artifacts[-1]
        run_manifest.checkpoint_hashes[path.name] = record.sha256
    return inventory
