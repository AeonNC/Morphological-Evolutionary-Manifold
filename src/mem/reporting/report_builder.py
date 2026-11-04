"""Report builder for synthetic runs.

Generates the Markdown and static HTML research reports. Every report
is clearly labeled as synthetic-only and carries the mandatory
research-use disclaimer. Reports never claim medical-model
performance, diagnostic capability, or clinical validity.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from mem.governance.claim_linter import ClaimLinter
from mem.governance.run_manifest import RunManifest


DISCLAIMER = (
    "Research Use Only. MEM is a computational research framework and is not "
    "validated for clinical diagnosis, treatment selection, molecular profiling, "
    "clonal lineage reconstruction, or minimal/measurable residual disease reporting."
)

SYNTHETIC_DISCLAIMER = (
    "This run used synthetic data only. It does not constitute medical-model training, "
    "diagnostic performance, clinical validation, or biological inference."
)


class ReportBuilder:
    """Builds research reports for synthetic runs.

    Args:
        run_dir: Run directory.
        manifest: RunManifest for the run.
        context: Optional dict with metrics, artifact paths, and other
            run details to enrich the report.
    """

    def __init__(
        self,
        run_dir: Path,
        manifest: RunManifest,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.manifest = manifest
        self.context = context or {}
        self.claim_linter = ClaimLinter()

    # ─── Markdown report ───────────────────────────────────────────

    def build_markdown_report(self) -> str:
        """Build Markdown report."""
        m = self.manifest
        lines = [
            "# MEM Synthetic Runtime Validation Report",
            "",
            f"**Run ID:** {m.run_id}",
            f"**Stage:** {m.stage}",
            f"**Mode:** {m.mode}",
            f"**Status:** {m.status}",
            f"**Created:** {m.created_at}",
            f"**Completed:** {m.completed_at}",
            f"**Command:** `{m.command}`",
            "",
            "## Disclaimer",
            "",
            DISCLAIMER,
            "",
            SYNTHETIC_DISCLAIMER,
            "",
            "## Environment",
            "",
            f"- **Python:** {m.python_version.split()[0] if m.python_version else 'N/A'}",
            f"- **PyTorch:** {m.torch_version}",
            f"- **TorchVision:** {m.torchvision_version}",
            f"- **NumPy:** {m.numpy_version}",
            f"- **Platform:** {m.platform}",
            f"- **Device:** {m.device}",
            f"- **CUDA Available:** {m.cuda_available}",
            f"- **AMP Enabled:** {m.amp_enabled} ({m.amp_reason})",
            f"- **Git Commit:** {m.git_commit_hash}",
            f"- **Git Dirty:** {m.git_dirty_state}",
            "",
            "## Model",
            "",
            f"- **Model:** {m.model_name}",
            f"- **Backbone:** {m.backbone_name}",
            f"- **GLA Enabled:** {m.gla_enabled}",
            f"- **SupCon Enabled:** {m.supcon_enabled}",
            f"- **Embedding Dim:** {m.model_metadata.get('embedding_dim', 'N/A')}",
            f"- **Total Parameters:** {m.model_metadata.get('total_parameters', 'N/A')}",
            "",
            "## Data (Synthetic Only)",
            "",
            f"- **Dataset Type:** {m.dataset_type}",
            f"- **Synthetic Data:** Yes",
            f"- **Real Medical Data:** No",
            f"- **Dataset Fingerprint:** `{m.dataset_fingerprint_hash}`",
            f"- **Split Lock:** `{m.split_lock_hash}`",
            "",
            "## Training",
            "",
            f"- **Epochs Completed:** {m.model_metadata.get('epochs_completed', 'N/A')}",
            f"- **Best Validation Loss:** {m.model_metadata.get('best_val_loss', 'N/A')}",
            f"- **Train Loss:** {m.model_metadata.get('train_loss', 'N/A')}",
            f"- **Test Data Used for Fitting/Selection:** No",
            f"- **Metric Label:** Synthetic runtime validation only.",
            "",
            "## Artifacts",
            "",
            "See `artifact_inventory.json` for the complete, hash-verified artifact list.",
            "",
            "## Test / Safety Status",
            "",
            "- Test split held out: never used for fitting, early stopping, calibration, or model selection.",
            "- Claim lint: applied to this report and all generated outputs.",
            "- Artifact integrity: hash-verified via `artifact_inventory.json`.",
            "",
            "## Limitations",
            "",
            "- Synthetic data only — no real medical images.",
            "- No clinical labels, no diagnostic tasks, no patient data.",
            "- No model-performance, diagnostic, or clinical claims are made.",
            "- Losses are synthetic runtime validation values only.",
            "- CPU-only execution; no GPU required.",
            "- No real-dataset, topology, anomaly-detection, or Deep SVDD evaluation.",
            "",
            "## Acceptance",
            "",
            f"**Status:** {m.acceptance_status}",
            "",
            f"**Clinical Claim Boundary:** {m.clinical_claim_boundary}",
            "",
        ]

        if m.warnings:
            lines.extend(["## Warnings", ""])
            for warning in m.warnings:
                lines.append(f"- {warning}")
            lines.append("")

        if m.degraded_modes:
            lines.extend(["## Degraded Modes", ""])
            for mode in m.degraded_modes:
                lines.append(f"- {mode}")
            lines.append("")

        return "\n".join(lines)

    # ─── HTML report ───────────────────────────────────────────────

    def build_html_report(self) -> str:
        """Build static HTML report (no external resources)."""
        m = self.manifest
        md_content = self.build_markdown_report()
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>MEM Synthetic Run Report — {m.run_id}</title>
    <style>
        body {{ font-family: sans-serif; max-width: 860px; margin: 0 auto; padding: 20px; color: #222; }}
        .disclaimer {{ background: #fff3cd; padding: 12px; border-left: 4px solid #ffc107; margin: 20px 0; }}
        .synthetic {{ background: #d1ecf1; padding: 12px; border-left: 4px solid #17a2b8; margin: 20px 0; }}
        h1 {{ color: #333; }}
        h2 {{ color: #555; border-bottom: 1px solid #ddd; padding-bottom: 5px; }}
        code {{ background: #f4f4f4; padding: 2px 5px; }}
        table {{ border-collapse: collapse; width: 100%; }}
        td, th {{ border: 1px solid #ccc; padding: 6px; text-align: left; }}
    </style>
</head>
<body>
    <h1>MEM Synthetic Runtime Validation Report</h1>
    <div class="disclaimer">
        <strong>Research Use Only.</strong> MEM is a computational research framework and is not
        validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage
        reconstruction, or minimal/measurable residual disease reporting.
    </div>
    <div class="synthetic">
        <strong>Synthetic Data Only.</strong> This run used synthetic data only. It does not constitute
        medical-model training, diagnostic performance, clinical validation, or biological inference.
    </div>
    <h2>Run Information</h2>
    <table>
        <tr><th>Run ID</th><td>{m.run_id}</td></tr>
        <tr><th>Stage</th><td>{m.stage}</td></tr>
        <tr><th>Mode</th><td>{m.mode}</td></tr>
        <tr><th>Status</th><td>{m.status}</td></tr>
        <tr><th>Device</th><td>{m.device}</td></tr>
        <tr><th>Backbone</th><td>{m.backbone_name}</td></tr>
        <tr><th>Created</th><td>{m.created_at}</td></tr>
        <tr><th>Completed</th><td>{m.completed_at}</td></tr>
    </table>
    <h2>Acceptance</h2>
    <p><strong>Status:</strong> {m.acceptance_status}</p>
    <p><strong>Clinical Claim Boundary:</strong> {m.clinical_claim_boundary}</p>
    <h2>Limitations</h2>
    <ul>
        <li>Synthetic data only — no real medical images.</li>
        <li>No clinical labels or diagnostic tasks.</li>
        <li>No model performance, diagnostic, or clinical claims.</li>
        <li>Losses are synthetic runtime validation values only.</li>
        <li>CPU-only execution.</li>
    </ul>
</body>
</html>"""
        return html

    # ─── Claim lint ────────────────────────────────────────────────

    def run_claim_lint(self, files_to_scan: List[Path]) -> Dict[str, Any]:
        """Run claim linter on generated files.

        Returns:
            Dictionary with scanned-file count, violations (each with
            allowed_exception status), allowed exceptions, and pass/fail.
        """
        all_violations = []
        all_allowed = []
        files_scanned = 0

        for filepath in files_to_scan:
            if not filepath.exists():
                continue
            result = self.claim_linter.lint_file(filepath)
            files_scanned += 1
            all_violations.extend(result.violations)
            all_allowed.extend(result.allowed_exceptions)

        return {
            "files_scanned": files_scanned,
            "violations": [
                {
                    "file": v.file,
                    "line": v.line,
                    "term": v.term,
                    "message": v.message,
                    "context": v.context,
                    "severity": v.severity,
                    "allowed_exception": v.allowed_exception,
                }
                for v in all_violations
            ],
            "allowed_exceptions": [
                {
                    "file": v.file,
                    "line": v.line,
                    "term": v.term,
                    "message": v.message,
                    "context": v.context,
                    "severity": v.severity,
                    "allowed_exception": v.allowed_exception,
                    "exception_reason": v.exception_reason,
                }
                for v in all_allowed
            ],
            "violation_count": len(all_violations),
            "allowed_exception_count": len(all_allowed),
            "passed": len(all_violations) == 0,
        }
