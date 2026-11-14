"""MEM Command-Line Interface (package).

All commands support --help, --config, --output-dir, --seed, --device,
--dry-run. Heavy/optional dependencies are imported lazily inside the
command handlers so that ``import mem.cli`` and ``python -m mem.cli
--help`` never initialize CUDA or require optional packages.

Research Use Only. MEM is a computational research framework and is not
validated for clinical diagnosis, treatment selection, molecular
profiling, clonal lineage reconstruction, or minimal/measurable residual
disease reporting.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

from mem import DISCLAIMER, __version__
from mem.cli.common import (
    console,
    get_output_dir,
    load_config,
    print_disclaimer,
    show_version,
)
from mem.governance.mechanical_gates import verify_gates_for_stage


app = typer.Typer(
    name="mem",
    help="MEM: Morphological Evolutionary Manifold — Research-only "
         "computational hematology framework. Research Use Only. Not "
         "validated for clinical diagnosis, treatment selection, molecular "
         "profiling, clonal lineage reconstruction, or minimal/measurable "
         "residual disease reporting.",
    add_completion=False,
    no_args_is_help=True,
)


def version_callback(value: bool) -> None:
    if value:
        show_version()
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=version_callback, is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """MEM: Morphological Evolutionary Manifold.

    Research Use Only. Not validated for clinical diagnosis, treatment
    selection, molecular profiling, clonal lineage reconstruction, or
    minimal/measurable residual disease reporting.
    """
    console.print(f"[bold blue]MEM[/bold blue] v{__version__}")
    print_disclaimer()


# ─── Governance Commands ───────────────────────────────────────────


@app.command()
def claim_lint(
    path: Optional[str] = typer.Option(
        None, "--path", help="File or directory to lint (default: outputs/)."
    ),
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run claim linter on generated outputs."""
    from mem.governance.claim_linter import ClaimLinter

    console.print("[bold]Running claim linter...[/bold]")
    linter = ClaimLinter()
    target = Path(path) if path else Path("outputs")
    if not target.exists():
        console.print(f"[red]Path not found: {target}[/red]")
        raise typer.Exit(code=1)
    if target.is_file():
        result = linter.lint_file(target)
    else:
        result = linter.lint_directory(target)
    console.print(f"Files scanned: {result.files_scanned}")
    console.print(f"Violations found: {len(result.violations)}")
    if result.violations:
        for v in result.violations:
            console.print(f"  [red]VIOLATION:[/red] {v.file}: {v.term} — {v.message}")
        console.print("[red]Claim linter FAILED. Reports blocked.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Claim linter PASSED.[/green]")


@app.command(name="env-preflight")
def env_preflight(
    strict: bool = typer.Option(
        False, "--strict",
        help="Also fail (exit 1) when the Python version is outside the "
             "project's supported range, not only when a core dependency "
             "is missing.",
    ),
) -> None:
    """Report Python/platform and which dependency groups are installed.

    Never imports a heavy/optional package itself; only checks whether
    it would be importable. Exits non-zero only when a *core*
    dependency is missing (or, with --strict, when the Python version
    is outside the supported range) — a missing optional group
    (detection/representation/topology/application) is reported but is
    not by itself a failure, per the project's dependency-group policy.
    """
    from mem.governance.environment import check_environment

    report = check_environment(strict=strict)

    console.print(f"Python version: {report.python_version}")
    console.print(f"Platform: {report.platform}")
    if report.python_in_supported_range:
        console.print("[green]Python version is within the supported range.[/green]")
    else:
        console.print(
            "[yellow]Python version is OUTSIDE the project's supported range "
            "(see pyproject.toml requires-python).[/yellow]"
        )

    for group, modules in report.group_status.items():
        missing = [m for m, ok in modules.items() if not ok]
        if not missing:
            console.print(f"[green]{group}: all dependencies installed.[/green]")
        elif group == "core":
            console.print(f"[red]{group}: MISSING {missing}[/red]")
        else:
            console.print(f"[yellow]{group}: missing (optional) {missing}[/yellow]")

    if report.blocking:
        console.print("[red]Environment preflight FAILED.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Environment preflight PASSED.[/green]")


@app.command()
def verify_safety(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run all safety verifications."""
    from mem.governance.safety import SafetyVerifier

    console.print("[bold]Running safety verification...[/bold]")
    verifier = SafetyVerifier()
    result = verifier.verify_all()
    if not result.passed:
        console.print("[red]Safety verification FAILED.[/red]")
        for failure in result.failures:
            console.print(f"  [red]FAILURE:[/red] {failure}")
        raise typer.Exit(code=1)
    console.print("[green]Safety verification PASSED.[/green]")


@app.command()
def verify_release(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run release gate verification."""
    from mem.governance.gates import GateVerifier

    console.print("[bold]Running release gate verification...[/bold]")
    verifier = GateVerifier()
    result = verifier.verify_all_gates()
    if not result.passed:
        console.print("[red]Release gate verification FAILED.[/red]")
        for failure in result.failures:
            console.print(f"  [red]FAILURE:[/red] {failure}")
        raise typer.Exit(code=1)
    console.print("[green]Release gate verification PASSED.[/green]")


@app.command()
def run_redteam(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run red-team adversarial tests."""
    console.print("[bold]Running red-team tests...[/bold]")
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/redteam/", "-v", "--tb=short"],
        capture_output=True,
        text=True,
    )
    console.print(result.stdout)
    if result.returncode != 0:
        console.print("[red]Red-team tests FAILED.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Red-team tests PASSED.[/green]")


@app.command()
def security_scan(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run dependency vulnerability scan."""
    from mem.security.sbom import SBOMGenerator

    console.print("[bold]Running security scan...[/bold]")
    generator = SBOMGenerator()
    sbom = generator.generate()
    console.print(f"Packages scanned: {len(sbom.packages)}")
    console.print("[green]Security scan complete.[/green]")


@app.command()
def privacy_scan(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run privacy scanner on the data directory."""
    from mem.privacy.scanner import PrivacyScanner

    console.print("[bold]Running privacy scan...[/bold]")
    scanner = PrivacyScanner()
    result = scanner.scan_directory(Path("data"))
    console.print(f"Files scanned: {result.files_scanned}")
    console.print(f"PHI detections: {len(result.detections)}")
    if result.detections:
        for d in result.detections:
            console.print(f"  [red]PHI DETECTED:[/red] {d.file}: {d.pattern_type}")
        console.print("[red]Privacy scan FAILED.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Privacy scan PASSED.[/green]")


# ─── Data Commands ─────────────────────────────────────────────────


@app.command()
def acquire_data(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Acquire datasets from configured sources."""
    console.print("[bold]Acquiring data...[/bold]")
    console.print("[red]FAIL CLOSED: Data acquisition not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement dataset-specific adapters in Stage 1.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def audit_data(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Audit data for provenance, schema, and quality."""
    console.print("[bold]Auditing data...[/bold]")
    console.print("[red]FAIL CLOSED: Data audit not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement data audit in Stage 1.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def build_manifest(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Build master manifest from raw data."""
    console.print("[bold]Building manifest...[/bold]")
    console.print("[red]FAIL CLOSED: Manifest builder not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement manifest builder in Stage 1.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def find_duplicates(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Find exact and near-duplicate images."""
    console.print("[bold]Finding duplicates...[/bold]")
    console.print("[red]FAIL CLOSED: Duplicate detection not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement duplicate detection in Stage 1.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def split_data(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Create group-aware splits."""
    console.print("[bold]Creating splits...[/bold]")
    console.print("[red]FAIL CLOSED: Split creation not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement split creation in Stage 1.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def lock_split(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Lock current split with SplitLock."""
    console.print("[bold]Locking split...[/bold]")
    console.print("[red]FAIL CLOSED: Split lock not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement split lock in Stage 1.[/yellow]")
    raise typer.Exit(code=1)


# ─── Training Commands ─────────────────────────────────────────────


@app.command()
def train_detector(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Train YOLO detector."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 3", Path(output_dir) if output_dir else None)

    from mem.cli.detector import fail_closed_not_implemented


    console.print("[bold]Training detector...[/bold]")
    fail_closed_not_implemented("Detector training", "Stage 3")


@app.command()
def evaluate_detector(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Evaluate YOLO detector."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 3", Path(output_dir) if output_dir else None)

    from mem.cli.detector import fail_closed_not_implemented

    console.print("[bold]Evaluating detector...[/bold]")
    fail_closed_not_implemented("Detector evaluation", "Stage 3")


@app.command()
def extract_patches(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Extract cell patches with provenance."""
    console.print("[bold]Extracting patches...[/bold]")
    console.print("[red]FAIL CLOSED: Patch extraction not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement patch extraction in Stage 3.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def pretrain(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Pretrain morphology encoder."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 4", Path(output_dir) if output_dir else None)

    console.print("[bold]Pretraining...[/bold]")
    console.print("[red]FAIL CLOSED: Pretraining not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement pretraining in Stage 4.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def finetune(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Finetune on downstream task."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 4", Path(output_dir) if output_dir else None)

    console.print("[bold]Finetuning...[/bold]")
    console.print("[red]FAIL CLOSED: Finetuning not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement finetuning in Stage 4.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def calibrate(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Calibrate classifier."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 4", Path(output_dir) if output_dir else None)

    console.print("[bold]Calibrating...[/bold]")
    console.print("[red]FAIL CLOSED: Calibration not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement calibration in Stage 4.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def extract_embeddings(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Extract cell-level morphology embeddings."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 4", Path(output_dir) if output_dir else None)

    console.print("[bold]Extracting embeddings...[/bold]")
    console.print("[red]FAIL CLOSED: Embedding extraction not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement embedding extraction in Stage 4.[/yellow]")
    raise typer.Exit(code=1)


# ─── Analysis Commands ─────────────────────────────────────────────


@app.command()
def run_topology(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run topological data analysis."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 6", Path(output_dir) if output_dir else None)

    console.print("[bold]Running topology analysis...[/bold]")
    console.print("[red]FAIL CLOSED: Topology analysis not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement topology analysis in Stage 6.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def build_mixtures(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Build controlled low-prevalence mixtures."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 8", Path(output_dir) if output_dir else None)

    console.print("[bold]Building mixtures...[/bold]")
    console.print("[red]FAIL CLOSED: Mixture building not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement mixture building in Stage 7.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def train_anomaly(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Train anomaly detection models."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 8", Path(output_dir) if output_dir else None)

    console.print("[bold]Training anomaly models...[/bold]")
    console.print("[red]FAIL CLOSED: Anomaly training not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement anomaly training in Stage 7.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def evaluate(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Run full evaluation suite."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 4", Path(output_dir) if output_dir else None)

    console.print("[bold]Running evaluation...[/bold]")
    console.print("[red]FAIL CLOSED: Evaluation not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement evaluation in Stage 5.[/yellow]")
    raise typer.Exit(code=1)


# ─── Reporting Commands ────────────────────────────────────────────


@app.command()
def build_knowledge_graph(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Build morphology-biology prior knowledge graph."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 8", Path(output_dir) if output_dir else None)

    console.print("[bold]Building knowledge graph...[/bold]")
    console.print("[red]FAIL CLOSED: Knowledge graph not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement knowledge graph in Stage 8.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def make_figures(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Generate figures for reports."""
    # Mechanical Gate Check
    verify_gates_for_stage("Stage 9", Path(output_dir) if output_dir else None)

    console.print("[bold]Generating figures...[/bold]")
    console.print("[red]FAIL CLOSED: Figure generation not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement figure generation in Stage 9.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def build_report(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Build final research report."""
    console.print("[bold]Building report...[/bold]")
    console.print("[red]FAIL CLOSED: Report builder not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement report builder in Stage 9.[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def build_synthetic_report(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory to report on"),
) -> None:
    """Rebuild the synthetic runtime report for an existing run."""
    from mem.cli.synthetic import build_synthetic_report as _build

    report = _build(Path(run_dir))
    console.print(f"[green]Report rebuilt: {run_dir}[/green]")
    console.print(f"Status: {report.get('status')}")


# ─── Demo Command ──────────────────────────────────────────────────


@app.command()
def launch_demo(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Launch research-only Streamlit demo."""
    console.print("[bold]Launching demo...[/bold]")
    print_disclaimer()
    console.print("[red]FAIL CLOSED: Streamlit demo not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement Streamlit demo in Stage 10.[/yellow]")
    raise typer.Exit(code=1)


# ─── Setup Command ─────────────────────────────────────────────────


@app.command()
def setup_colab(
    config: str = typer.Option("configs/base.yaml", "--config", help="Config file path"),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without writing"),
) -> None:
    """Setup Google Colab environment."""
    console.print("[bold]Setting up Colab environment...[/bold]")
    console.print("[red]FAIL CLOSED: Colab setup not yet implemented.[/red]")
    console.print("[yellow]Repair: Implement Colab setup in Stage 0.[/yellow]")
    raise typer.Exit(code=1)


# ─── Synthetic Run Commands ────────────────────────────────────────


@app.command()
def run_synthetic_representation(
    config: str = typer.Option(
        "configs/pretrain/synthetic_tiny_supcon.yaml", "--config",
        help="Config file path",
    ),
    output_dir: str = typer.Option(None, "--output-dir", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("cpu", "--device", help="Device (cpu/cuda)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without training"),
    allow_overwrite: bool = typer.Option(
        False, "--allow-overwrite", help="Allow overwriting an existing run",
    ),
) -> None:
    """Run persistent synthetic representation training."""
    from mem.cli.synthetic import run_synthetic_representation as _run

    if dry_run:
        console.print("[yellow]Dry run — validating config only.[/yellow]")
        if not Path(config).exists():
            console.print(f"[red]Config not found: {config}[/red]")
            raise typer.Exit(code=1)
        console.print("[green]Config valid.[/green]")
        return

    output = Path(output_dir) if output_dir else Path("outputs/runs")
    run_dir = _run(
        config_path=Path(config),
        output_dir=output,
        seed=seed,
        device=device,
        allow_overwrite=allow_overwrite,
    )
    console.print(f"[green]Run completed: {run_dir}[/green]")


@app.command()
def verify_synthetic_run(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory to verify"),
) -> None:
    """Verify a synthetic run meets release-gate criteria."""
    from mem.cli.synthetic import verify_synthetic_run as _verify

    report = _verify(Path(run_dir))
    console.print(f"Status: {report['status']}")
    if report["errors"]:
        console.print("[red]Errors:[/red]")
        for error in report["errors"]:
            console.print(f"  - {error}")
    if report["warnings"]:
        console.print("[yellow]Warnings:[/red]")
        for warning in report["warnings"]:
            console.print(f"  - {warning}")

    if report["status"] == "BLOCKED":
        raise typer.Exit(code=1)


@app.command()
def inspect_run(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory to inspect"),
) -> None:
    """Inspect a run directory."""
    run_path = Path(run_dir)
    if not run_path.exists():
        console.print(f"[red]Run directory not found: {run_dir}[/red]")
        raise typer.Exit(code=1)

    manifest_path = run_path / "run_manifest.json"
    if manifest_path.exists():
        from mem.governance.run_manifest import RunManifest

        manifest = RunManifest.load(manifest_path)
        console.print(f"Run ID: {manifest.run_id}")
        console.print(f"Status: {manifest.status}")
        console.print(f"Stage: {manifest.stage}")
        console.print(f"Backbone: {manifest.backbone_name}")
        console.print(f"Device: {manifest.device}")
    else:
        console.print("[red]RunManifest not found.[/red]")
        raise typer.Exit(code=1)


@app.command()
def list_runs(
    output_root: str = typer.Option("outputs/runs", "--output-root", help="Output root directory"),
) -> None:
    """List all runs in the output root."""
    root = Path(output_root)
    if not root.exists():
        console.print(f"[red]Output root not found: {output_root}[/red]")
        raise typer.Exit(code=1)

    runs = sorted(
        [d for d in root.iterdir() if d.is_dir() and (d / "run_manifest.json").exists()]
    )
    if not runs:
        console.print("[yellow]No runs found.[/yellow]")
        return

    console.print(f"Found {len(runs)} run(s):")
    for run_dir in runs:
        from mem.governance.run_manifest import RunManifest

        manifest = RunManifest.load(run_dir / "run_manifest.json")
        console.print(f"  - {manifest.run_id}: {manifest.status} ({manifest.stage})")
