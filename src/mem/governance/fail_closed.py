"""Fail-closed error handling.

Any validation failure raises FailClosedError, which stops execution
and blocks all downstream artifacts.
"""
from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional


class FailClosedError(Exception):
    """Raised when a validation failure requires execution to stop.

    This error:
    1. Stops execution immediately.
    2. Returns a non-zero error code.
    3. Logs a structured failure artifact.
    4. Explains what failed and how to repair it.
    5. Marks all downstream artifacts invalid.
    6. Blocks model training, evaluation, report generation, and release.
    """

    def __init__(
        self,
        message: str,
        stage: str = "",
        details: Optional[dict] = None,
        repair_hint: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.details = details or {}
        self.repair_hint = repair_hint
        self.timestamp = datetime.utcnow().isoformat()

    def to_dict(self) -> dict:
        return {
            "error_type": "FailClosedError",
            "message": self.message,
            "stage": self.stage,
            "details": self.details,
            "repair_hint": self.repair_hint,
            "timestamp": self.timestamp,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save_failure_artifact(self, output_dir: Path) -> Path:
        """Save structured failure artifact."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        failure_file = output_dir / f"failure_{self.timestamp.replace(':', '-')}.json"
        failure_file.write_text(self.to_json())
        return failure_file


def fail(
    message: str,
    stage: str = "",
    details: Optional[dict] = None,
    repair_hint: str = "",
    exit_code: int = 1,
    **kwargs,
) -> None:
    """Fail closed: stop execution and log structured failure.

    Args:
        message: What failed.
        stage: Which stage failed.
        details: Additional details.
        repair_hint: How to repair the failure.
        exit_code: Non-zero exit code.
        **kwargs: Additional keyword arguments (e.g., repair, output_dir).
    """
    # Handle 'repair' as alias for 'repair_hint'
    if "repair" in kwargs and not repair_hint:
        repair_hint = kwargs.pop("repair")
    # Handle 'output_dir' parameter
    output_dir = kwargs.pop("output_dir", None)

    error = FailClosedError(message, stage, details, repair_hint)
    # Log to stderr
    print(f"[FAIL CLOSED] {message}", file=sys.stderr)
    if repair_hint:
        print(f"[REPAIR HINT] {repair_hint}", file=sys.stderr)
    # Save failure artifact
    try:
        failure_dir = Path(output_dir) if output_dir else Path("outputs/failures")
        failure_file = error.save_failure_artifact(failure_dir)
        print(f"[FAILURE ARTIFACT] {failure_file}", file=sys.stderr)
    except Exception:
        pass
    sys.exit(exit_code)
