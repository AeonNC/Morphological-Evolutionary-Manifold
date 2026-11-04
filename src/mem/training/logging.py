"""Structured JSONL logging for training runs.

CPU-safe. No PHI, no secrets. Persists events, warnings, failures, and
degraded-mode status as JSONL. All log lines are flat JSON objects.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utcnow() -> str:
    return datetime.utcnow().isoformat()


class JsonlLogger:
    """Append-only JSONL event logger.

    Usage:
        logger = JsonlLogger(run_dir / "logs" / "events.jsonl")
        logger.log_event("epoch_end", epoch=1, loss=0.42)
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: Dict[str, Any]) -> None:
        # Atomic-ish append: single write of one JSON line.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def log_event(self, event: str, **fields: Any) -> None:
        """Log a structured event."""
        record = {"timestamp": _utcnow(), "event": event}
        record.update(fields)
        self._write(record)

    def log_warning(self, message: str, **fields: Any) -> None:
        """Log a warning."""
        self._write({
            "timestamp": _utcnow(),
            "event": "warning",
            "level": "warning",
            "message": message,
            **fields,
        })

    def log_failure(self, message: str, **fields: Any) -> None:
        """Log a failure."""
        self._write({
            "timestamp": _utcnow(),
            "event": "failure",
            "level": "error",
            "message": message,
            **fields,
        })

    def log_degraded(self, mode: str, reason: str, **fields: Any) -> None:
        """Log entry into a degraded mode."""
        self._write({
            "timestamp": _utcnow(),
            "event": "degraded_mode",
            "level": "warning",
            "degraded_mode": mode,
            "reason": reason,
            **fields,
        })


class TrainingLogger:
    """Logger for per-epoch training metrics (training.jsonl)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Log one epoch of metrics.

        Args:
            epoch: Epoch index.
            metrics: Flat metric dictionary. Non-finite values are
                recorded as strings so the log stays parseable.
        """
        safe_metrics: Dict[str, Any] = {}
        for key, value in metrics.items():
            if isinstance(value, float):
                if value != value or value in (float("inf"), float("-inf")):
                    safe_metrics[key] = "NON_FINITE"
                else:
                    safe_metrics[key] = value
            else:
                safe_metrics[key] = value
        self._append({
            "timestamp": _utcnow(),
            "epoch": int(epoch),
            **safe_metrics,
        })

    def _append(self, record: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


def write_console_summary(path: Path, lines: List[str]) -> Path:
    """Write a plain-text console summary (no PHI/secrets)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
