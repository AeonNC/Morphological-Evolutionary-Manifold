import sys
from pathlib import Path
from typing import List, Dict, Optional
import typer
from rich.console import Console

from mem.governance.gates import GateVerifier, GATE_DEFINITIONS

console = Console()

def verify_gates_for_stage(stage_id: str, current_output_dir: Optional[Path] = None) -> None:
    """
    Mechanical Gate Enforcer.
    Checks that all gates required for the given stage have passed.

    Args:
        stage_id: The stage identifier (e.g., 'Stage 3')
        current_output_dir: Optional path to the output directory to check audits in.
    """
    # Mapping of stages to the latest gate they require.
    # Stage 1: G1 (Provenance/Schema)
    # Stage 3: G4 (Preprocessing/QC)
    # Stage 4: G5 (Training Safety)
    # Stage 6: G7 (Topology)
    # Stage 8: G8 (Rare-Cell mixtures)
    # Stage 9: G9 (Reporting)
    # Stage 10: G10 (Release)
    STAGE_GATE_MAP = {
        "Stage 1": "G1",
        "Stage 3": "G4",
        "Stage 4": "G5",
        "Stage 6": "G7",
        "Stage 8": "G8",
        "Stage 9": "G9",
        "Stage 10": "G10",
    }

    if stage_id not in STAGE_GATE_MAP:
        # If stage is not mapped, we don't block by default, but we log it.
        return

    required_gate = STAGE_GATE_MAP[stage_id]

    # We use a specialized verifier to check up to the required gate.
    # If output_dir is provided, we check audits there; otherwise, default outputs/audits.
    verifier = GateVerifier(gates_dir=current_output_dir / "audits" if current_output_dir else None)

    # We only need to verify gates up to the required_gate.
    all_gates = sorted(GATE_DEFINITIONS.keys())
    try:
        target_idx = all_gates.index(required_gate)
    except ValueError:
        console.print(f"[red]CRITICAL ERROR: Gate {required_gate} not defined in GATE_DEFINITIONS.[/red]")
        sys.exit(1)

    gates_to_check = all_gates[:target_idx + 1]

    passed = True
    failures = []

    for gate in gates_to_check:
        if not verifier.verify_gate(gate):
            passed = False
            # Extract failures for this specific gate from the result object
            failures.extend([f for f in verifier.result.failures if f.startswith(f"[{gate}]")])

    if not passed:
        console.print(f"\n[bold red]🛑 MECHANICAL GATE BLOCK: {stage_id}[/bold red]")
        console.print(f"Execution blocked. Stage {stage_id} requires all gates up to [bold]{required_gate}[/bold] to pass.")
        for failure in failures:
            console.print(f"  [red]❌ {failure}[/red]")
        console.print("\n[yellow]Repair: Run the missing audit commands and ensure gate files are signed as PASS.[/yellow]")
        sys.exit(1)

    console.print(f"[green]✅ Mechanical Gates passed for {stage_id} (up to {required_gate}).[/green]")
