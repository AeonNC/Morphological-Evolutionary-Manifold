"""Logging: structured logging with redaction."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


class RedactingFormatter(logging.Formatter):
    """Formatter that redacts potential PHI and secrets."""

    REDACT_PATTERNS = [
        (r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED-SSN]"),
        (r"\bMRN[:\s]*\d+\b", "[REDACTED-MRN]"),
        (r"\bDOB[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "[REDACTED-DOB]"),
        (r"sk-[a-zA-Z0-9]{20,}", "[REDACTED-KEY]"),
        (r"AKIA[0-9A-Z]{16}", "[REDACTED-KEY]"),
    ]

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        import re
        for pattern, replacement in self.REDACT_PATTERNS:
            message = re.sub(pattern, replacement, message)
        return message


def setup_logging(
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
    name: str = "mem",
) -> logging.Logger:
    """Setup structured logging.

    Args:
        log_dir: Directory for log files. If None, console only.
        level: Logging level.
        name: Logger name.

    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = RedactingFormatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{name}.log")
        file_handler.setLevel(level)
        file_formatter = RedactingFormatter(
            "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "mem") -> logging.Logger:
    """Get logger instance."""
    return logging.getLogger(name)
