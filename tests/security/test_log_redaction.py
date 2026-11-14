"""Tests for RedactingFormatter -- the Stage 1 contract's required
"secret redaction" test category applied to log output specifically
(as opposed to the privacy scanner's PHI redaction of data files,
already covered by tests/privacy/test_privacy_scan.py).
"""
from __future__ import annotations

import logging

from mem.utils.logging import RedactingFormatter


def _format(message: str) -> str:
    formatter = RedactingFormatter("%(message)s")
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg=message, args=(), exc_info=None,
    )
    return formatter.format(record)


class TestLogRedaction:
    def test_redacts_ssn(self):
        assert "123-45-6789" not in _format("patient ssn 123-45-6789")

    def test_redacts_openai_style_api_key(self):
        secret = "sk-" + "a" * 32
        out = _format(f"using key {secret}")
        assert secret not in out
        assert "[REDACTED-KEY]" in out

    def test_redacts_aws_access_key(self):
        secret = "AKIA" + "Q" * 16
        out = _format(f"aws key {secret}")
        assert secret not in out
        assert "[REDACTED-KEY]" in out

    def test_redacts_mrn(self):
        out = _format("MRN: 00912345 admitted")
        assert "00912345" not in out

    def test_non_sensitive_message_is_unchanged(self):
        message = "run started with seed 42 on device cpu"
        assert _format(message) == message
