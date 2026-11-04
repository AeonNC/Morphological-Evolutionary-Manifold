"""Placeholder detector command helpers.

Stage 3 (YOLO detector training/evaluation) is intentionally not
implemented in this synthetic-only, CPU-only stage. These helpers
fail closed with an actionable message.
"""
from __future__ import annotations

import typer

from mem.cli.common import console


def fail_closed_not_implemented(what: str, stage: str) -> None:
    """Fail closed with an actionable repair hint."""
    console.print(f"[red]FAIL CLOSED: {what} not yet implemented.[/red]")
    console.print(f"[yellow]Repair: Implement {what.lower()} in {stage}.[/yellow]")
    raise typer.Exit(code=1)
