"""Shared CLI helpers.

Keeps ``mem.cli`` importable without importing optional heavy
dependencies (torch, torchvision, timm, transformers). All heavy
imports are deferred into command handlers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from rich.console import Console

from mem import DISCLAIMER, __version__

console = Console()


def show_version() -> None:
    """Print version and research-only disclaimer."""
    console.print(f"MEM version: {__version__}")
    console.print(DISCLAIMER)


def load_config(config_path: Optional[str]) -> dict:
    """Load a YAML config file. Returns {} when no path is given."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        console.print(f"[red]Config file not found: {config_path}[/red]")
        raise SystemExit(1)
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_output_dir(output_dir: Optional[str]) -> Path:
    """Resolve an output directory, creating it if needed."""
    if output_dir is None:
        return Path("outputs")
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def print_disclaimer() -> None:
    """Print the research-only disclaimer."""
    console.print(f"[yellow]{DISCLAIMER}[/yellow]")
