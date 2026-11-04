"""Release gate verification for synthetic runs.

Implements the local synthetic release gate. A run is released only
when every safety, integrity, and claim-scope check passes. The gate
returns one of: PASS, PASS_WITH_DOCUMENTED_LIMITATIONS, BLOCKED.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from mem.governance.artifact_inventory import (
    ArtifactInventory,
    compute_file_hash,
    verify_artifact_paths,
)
from mem.governance.run_manifest import RunManifest


# Canonical list of required top-level run files.
REQUIRED_RUN_FILES = [
    "run_manifest.json",
    "resolved_config.yaml",
    "environment.txt",
    "dependency_versions.json",
    "dataset_fingerprint.json",
    "split_lock.json",
    "artifact_inventory.json",
    "warnings.json",
    "acceptance_status.json",
]


class ReleaseGateVerifier:
    """Verifies a run meets release-gate criteria.

    Usage:
        verifier = ReleaseGateVerifier(run_dir)
        report = verifier.verify()
        # report["status"] in {"PASS", "PASS_WITH_DOCUMENTED_LIMITATIONS", "BLOCKED"}
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.checks: Dict[str, Dict[str, Any]] = {}

    # ─── Check helpers ───────────────────────────────────────────

    def _record(self, name: str, passed: bool, detail: str = "",
                warning: bool = False) -> bool:
        self.checks[name] = {"passed": passed, "detail": detail}
        if not passed:
            if warning:
                self.warnings.append(f"[{name}] {detail}")
            else:
                self.errors.append(f"[{name}] {detail}")
        return passed

    # ─── Individual checks ───────────────────────────────────────

    def check_manifest(self) -> Optional[RunManifest]:
        """1. RunManifest exists and validates."""
        manifest_path = self.run_dir / "run_manifest.json"
        if not manifest_path.exists():
            self._record("manifest", False, "RunManifest not found")
            return None
        try:
            manifest = RunManifest.load(manifest_path)
        except Exception as e:
            self._record("manifest", False, f"RunManifest invalid: {e}")
            return None

        validation_errors = manifest.validate()
        if validation_errors:
            self._record(
                "manifest", False,
                "RunManifest validation failed: " + "; ".join(validation_errors),
            )
            return manifest

        # Tamper detection: manifest must be finalized and unaltered.
        if manifest.manifest_hash and not manifest.verify_integrity():
            self._record(
                "manifest", False,
                "RunManifest integrity check failed (possible tampering)",
            )
            return manifest

        self._record("manifest", True, "RunManifest valid")
        return manifest

    def check_config_hash(self, manifest: Optional[RunManifest]) -> None:
        """2. Resolved config exists and its hash matches the manifest."""
        config_path = self.run_dir / "resolved_config.yaml"
        if not config_path.exists():
            self._record("config_hash", False, "Resolved config not found")
            return
        if manifest is None:
            self._record("config_hash", False, "No manifest to compare hash")
            return
        actual_hash = compute_file_hash(config_path)
        if manifest.resolved_config_hash and actual_hash != manifest.resolved_config_hash:
            self._record(
                "config_hash", False,
                f"Config hash mismatch: manifest={manifest.resolved_config_hash} "
                f"actual={actual_hash}",
            )
            return
        self._record("config_hash", True, "Config hash matches")

    def check_dataset_fingerprint(self) -> None:
        """3. Dataset fingerprint exists and is parseable."""
        fp_path = self.run_dir / "dataset_fingerprint.json"
        if not fp_path.exists():
            self._record("dataset_fingerprint", False, "Dataset fingerprint not found")
            return
        try:
            with open(fp_path, encoding="utf-8") as f:
                fp = json.load(f)
            if not fp.get("sha256"):
                self._record("dataset_fingerprint", False, "Fingerprint missing sha256")
                return
        except Exception as e:
            self._record("dataset_fingerprint", False, f"Fingerprint not parseable: {e}")
            return
        self._record("dataset_fingerprint", True, "Dataset fingerprint present")

    def check_split_lock(self) -> None:
        """4. Split lock exists and verifies."""
        lock_path = self.run_dir / "split_lock.json"
        if not lock_path.exists():
            self._record("split_lock", False, "Split lock not found")
            return
        try:
            from mem.governance.split_lock import SplitLock
            lock = SplitLock.load(lock_path)
        except Exception as e:
            self._record("split_lock", False, f"Split lock not parseable: {e}")
            return
        if not lock.verify():
            self._record("split_lock", False, "Split lock verification failed")
            return
        self._record("split_lock", True, "Split lock valid")

    def check_checkpoints(self, manifest: Optional[RunManifest]) -> None:
        """5. Checkpoint files exist and match hashes."""
        if manifest is None:
            self._record("checkpoints", False, "No manifest for checkpoint paths")
            return
        ckpt_dir = self.run_dir / "checkpoints"
        for name, rel_path in manifest.checkpoint_paths.items():
            full = self.run_dir / rel_path if not Path(rel_path).is_absolute() else Path(rel_path)
            if not full.exists():
                self._record("checkpoints", False, f"Checkpoint missing: {name}")
                return
            # Verify .sha256 sidecar
            sidecar = full.with_suffix(full.suffix + ".sha256")
            if not sidecar.exists():
                self._record("checkpoints", False, f"Checkpoint sidecar missing: {name}")
                return
            expected = sidecar.read_text(encoding="utf-8").split()[0]
            actual = compute_file_hash(full)
            if expected != actual:
                self._record("checkpoints", False, f"Checkpoint hash mismatch: {name}")
                return
            # Cross-check against manifest-recorded hash
            if name in manifest.checkpoint_hashes and manifest.checkpoint_hashes[name] != actual:
                self._record("checkpoints", False, f"Manifest checkpoint hash mismatch: {name}")
                return
        self._record("checkpoints", True, "Checkpoints present and hash-verified")

    def check_embeddings(self, manifest: Optional[RunManifest]) -> None:
        """6. Embedding files exist and metadata matches config/checkpoint."""
        emb_dir = self.run_dir / "embeddings"
        npz_path = emb_dir / "validation_embeddings.npz"
        jsonl_path = emb_dir / "validation_embeddings.jsonl"
        schema_path = emb_dir / "embedding_schema.json"
        summary_path = emb_dir / "embedding_summary.json"

        for label, path in [
            ("npz", npz_path), ("jsonl", jsonl_path),
            ("schema", schema_path), ("summary", summary_path),
        ]:
            if not path.exists():
                self._record("embeddings", False, f"Embedding {label} not found")
                return

        # Validate schema matches config embedding_dim
        try:
            with open(schema_path, encoding="utf-8") as f:
                schema = json.load(f)
            expected_dim = schema.get("embedding_dimension")
            if manifest is not None:
                meta_dim = manifest.model_metadata.get("embedding_dim")
                if expected_dim is not None and meta_dim is not None and int(expected_dim) != int(meta_dim):
                    self._record(
                        "embeddings", False,
                        f"Embedding dim mismatch: schema={expected_dim} "
                        f"manifest={meta_dim}",
                    )
                    return
        except Exception as e:
            self._record("embeddings", False, f"Embedding schema not parseable: {e}")
            return

        # Validate JSONL round-trips
        try:
            count = 0
            with open(jsonl_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        json.loads(line)
                        count += 1
            if count == 0:
                self._record("embeddings", False, "Embedding JSONL is empty")
                return
        except Exception as e:
            self._record("embeddings", False, f"Embedding JSONL corrupt: {e}")
            return

        self._record("embeddings", True, "Embeddings present and metadata consistent")

    def check_calibration(self, manifest: Optional[RunManifest]) -> None:
        """7. Calibration provenance is valid."""
        calib_path = self.run_dir / "calibration" / "calibration_provenance.json"
        if not calib_path.exists():
            # Calibration may be legitimately skipped (no valid logits).
            self._record(
                "calibration", True,
                "Calibration provenance absent (skipped: no valid logits)",
                warning=True,
            )
            return
        try:
            with open(calib_path, encoding="utf-8") as f:
                prov = json.load(f)
        except Exception as e:
            self._record("calibration", False, f"Calibration provenance not parseable: {e}")
            return
        # Provenance must record the fit split as validation.
        fit_split = prov.get("fit_split", prov.get("split", ""))
        if fit_split not in ("val", "validation", "skipped", "skipped_no_logits", ""):
            self._record(
                "calibration", False,
                f"Calibration fit on non-validation split: {fit_split}",
            )
            return
        self._record("calibration", True, "Calibration provenance valid")

    def check_metrics(self) -> None:
        """8. Metrics are parseable and finite."""
        metrics_dir = self.run_dir / "metrics"
        for name in ["train_metrics.json", "validation_metrics.json"]:
            path = metrics_dir / name
            if not path.exists():
                self._record("metrics", False, f"Metrics file missing: {name}")
                return
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                self._record("metrics", False, f"Metrics not parseable ({name}): {e}")
                return
            if _contains_non_finite(data):
                self._record("metrics", False, f"Non-finite metric value in {name}")
                return
        self._record("metrics", True, "Metrics parseable and finite")

    def check_figures_tables(self) -> None:
        """9. Required figures/tables exist or have documented placeholders."""
        figures_dir = self.run_dir / "figures"
        figure_manifest = figures_dir / "figure_manifest.json"
        if figure_manifest.exists():
            try:
                with open(figure_manifest, encoding="utf-8") as f:
                    fm = json.load(f)
                for entry in fm.get("figures", []):
                    status = entry.get("status", "generated")
                    if status == "placeholder":
                        if not entry.get("placeholder_reason"):
                            self._record(
                                "figures_tables", False,
                                f"Placeholder figure without reason: {entry.get('name')}",
                            )
                            return
                    elif status == "generated":
                        p = figures_dir / entry.get("path", "")
                        if not p.exists():
                            self._record(
                                "figures_tables", False,
                                f"Generated figure missing: {entry.get('path')}",
                            )
                            return
            except Exception as e:
                self._record("figures_tables", False, f"Figure manifest not parseable: {e}")
                return
        else:
            self._record("figures_tables", False, "Figure manifest not found")
            return

        tables_dir = self.run_dir / "tables"
        table_manifest = tables_dir / "table_manifest.json"
        if not table_manifest.exists():
            self._record("figures_tables", False, "Table manifest not found")
            return
        self._record("figures_tables", True, "Figures/tables present or placeholders documented")

    def check_claim_lint(self) -> None:
        """10. Claim lint passes."""
        claim_path = self.run_dir / "reports" / "claim_lint_report.json"
        if not claim_path.exists():
            self._record("claim_lint", False, "Claim lint report not found")
            return
        try:
            with open(claim_path, encoding="utf-8") as f:
                result = json.load(f)
        except Exception as e:
            self._record("claim_lint", False, f"Claim lint report not parseable: {e}")
            return
        if not result.get("passed", False):
            self._record(
                "claim_lint", False,
                f"Claim lint failed with {len(result.get('violations', []))} violation(s)",
            )
            return
        self._record("claim_lint", True, "Claim lint passed")

    def check_artifact_inventory(self) -> None:
        """11. Artifact inventory exists and hashes match."""
        inv_path = self.run_dir / "artifact_inventory.json"
        if not inv_path.exists():
            self._record("artifact_inventory", False, "Artifact inventory not found")
            return
        # Path containment
        path_check = verify_artifact_paths(self.run_dir, inv_path)
        if not path_check["all_passed"]:
            self._record(
                "artifact_inventory", False,
                "Artifact paths outside run root: " + "; ".join(path_check["errors"]),
            )
            return
        # Full integrity (existence + hashes + staleness)
        with open(inv_path, encoding="utf-8") as f:
            inv_data = json.load(f)
        inventory = ArtifactInventory(
            self.run_dir,
            run_id=inv_data.get("run_id", ""),
            config_hash=inv_data.get("config_hash", ""),
        )
        from mem.governance.artifact_inventory import ArtifactRecord
        for a in inv_data.get("artifacts", []):
            inventory.artifacts.append(ArtifactRecord(**a))
        integrity = inventory.verify_integrity()
        if not integrity["all_passed"]:
            self._record(
                "artifact_inventory", False,
                "Artifact integrity failed: " + "; ".join(integrity["errors"][:5]),
            )
            return
        self._record("artifact_inventory", True, "Artifact inventory hashes match")

    def check_no_blocking_state(self, manifest: Optional[RunManifest]) -> None:
        """12. No degraded state or status blocks acceptance."""
        if manifest is None:
            self._record("blocking_state", False, "No manifest to check status")
            return
        if manifest.status in ("failed", "blocked"):
            self._record("blocking_state", False, f"Run status is {manifest.status}")
            return
        # Non-blocking degraded modes are documented limitations.
        if manifest.degraded_modes:
            detail = "Degraded modes documented: " + ", ".join(manifest.degraded_modes)
            self._record("blocking_state", True, detail)
            # Documented degraded modes are limitations, so the gate
            # reports PASS_WITH_DOCUMENTED_LIMITATIONS rather than PASS.
            self.warnings.append(f"[blocking_state] {detail}")
            return
        self._record("blocking_state", True, "No blocking degraded state")

    def check_disclaimer(self) -> None:
        """13. Research-only disclaimer is present in the report."""
        report_path = self.run_dir / "reports" / "synthetic_runtime_report.md"
        if not report_path.exists():
            self._record("disclaimer", False, "Report not found")
            return
        content = report_path.read_text(encoding="utf-8", errors="replace")
        if "Research Use Only" not in content:
            self._record("disclaimer", False, "Research-use disclaimer missing")
            return
        if "synthetic data only" not in content.lower():
            self._record("disclaimer", False, "Synthetic-only disclaimer missing")
            return
        self._record("disclaimer", True, "Research-only and synthetic disclaimers present")

    def check_no_clinical_claim(self) -> None:
        """14. No real-data/clinical claim exists outside excepted context."""
        report_path = self.run_dir / "reports" / "synthetic_runtime_report.md"
        if not report_path.exists():
            self._record("clinical_claim", False, "Report not found for clinical-claim scan")
            return
        from mem.governance.claim_linter import ClaimLinter
        linter = ClaimLinter()
        result = linter.lint_file(report_path)
        if not result.passed:
            self._record(
                "clinical_claim", False,
                f"Unsupported clinical/real-data claim detected: "
                + ", ".join(v.term for v in result.violations[:5]),
            )
            return
        self._record("clinical_claim", True, "No unsupported clinical/real-data claim")

    def check_path_containment(self) -> None:
        """15. All stored artifact paths remain within the run directory."""
        inv_path = self.run_dir / "artifact_inventory.json"
        if not inv_path.exists():
            self._record("path_containment", False, "Artifact inventory not found")
            return
        path_check = verify_artifact_paths(self.run_dir, inv_path)
        if not path_check["all_passed"]:
            self._record(
                "path_containment", False,
                "Paths outside run root: " + "; ".join(path_check["errors"]),
            )
            return
        self._record("path_containment", True, "All paths within run directory")

    # ─── Main entry point ────────────────────────────────────────

    def verify(self) -> Dict[str, Any]:
        """Run all release-gate checks.

        Returns:
            Report dictionary with status, errors, warnings, and per-check results.
        """
        self.errors = []
        self.warnings = []
        self.checks = {}

        manifest = self.check_manifest()
        self.check_config_hash(manifest)
        self.check_dataset_fingerprint()
        self.check_split_lock()
        self.check_checkpoints(manifest)
        self.check_embeddings(manifest)
        self.check_calibration(manifest)
        self.check_metrics()
        self.check_figures_tables()
        self.check_claim_lint()
        self.check_artifact_inventory()
        self.check_no_blocking_state(manifest)
        self.check_disclaimer()
        self.check_no_clinical_claim()
        self.check_path_containment()

        if self.errors:
            status = "BLOCKED"
        elif self.warnings:
            status = "PASS_WITH_DOCUMENTED_LIMITATIONS"
        else:
            status = "PASS"

        return {
            "run_dir": str(self.run_dir),
            "status": status,
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": self.checks,
            "timestamp": None,
        }


def _contains_non_finite(data: Any) -> bool:
    """Recursively check for NaN/Inf in a JSON-loaded structure."""
    if isinstance(data, float):
        return data != data or data in (float("inf"), float("-inf"))
    if isinstance(data, dict):
        return any(_contains_non_finite(v) for v in data.values())
    if isinstance(data, list):
        return any(_contains_non_finite(v) for v in data)
    return False
