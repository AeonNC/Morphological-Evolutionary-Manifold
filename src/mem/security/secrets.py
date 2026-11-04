"""Secret Scanner: detects secrets in code, configs, and outputs.

Fail-closed: any secret detection blocks the affected process.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set


@dataclass
class SecretMatch:
    """A single secret match."""
    file: str
    line: int
    secret_type: str
    message: str
    context: str


@dataclass
class SecretScanResult:
    """Result of secret scanning."""
    files_scanned: int = 0
    matches: List[SecretMatch] = field(default_factory=list)
    passed: bool = True

    def add_match(self, match: SecretMatch) -> None:
        self.matches.append(match)
        self.passed = False


# Secret patterns
SECRET_PATTERNS = [
    # API keys
    (r"sk-[a-zA-Z0-9]{20,}", "OpenAI API Key", "Potential OpenAI API key"),
    (r"AKIA[0-9A-Z]{16}", "AWS Access Key", "Potential AWS access key"),
    (r"ghp_[a-zA-Z0-9]{36}", "GitHub Token", "Potential GitHub token"),
    (r"eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}", "JWT Token", "Potential JWT token"),
    # Generic secrets
    (r"(?i)api[_-]?key['\"]?\s*[:=]\s*['\"][^'\"]{16,}['\"]", "API Key", "Potential API key in config"),
    (r"(?i)secret['\"]?\s*[:=]\s*['\"][^'\"]{8,}['\"]", "Secret", "Potential secret in config"),
    (r"(?i)password['\"]?\s*[:=]\s*['\"][^'\"]{8,}['\"]", "Password", "Potential password in config"),
    (r"(?i)token['\"]?\s*[:=]\s*['\"][^'\"]{16,}['\"]", "Token", "Potential token in config"),
    # Private keys
    (r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----", "Private Key", "Private key detected"),
]

# File extensions to scan
SCAN_EXTENSIONS = {".py", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".env", ".sh", ".md", ".txt"}

# Files to ignore
IGNORE_PATTERNS = [
    r"\.git/",
    r"__pycache__/",
    r"\.pytest_cache/",
    r"node_modules/",
    r"\.venv/",
    r"venv/",
    r"outputs/",
    r"data/",
    r"\.secrets\.baseline",
]


class SecretScanner:
    """Scans files for secrets.

    Usage:
        scanner = SecretScanner()
        result = scanner.scan_directory(Path("."))
        if not result.passed:
            # Block commit/release
            ...
    """

    def __init__(self, patterns: Optional[List[tuple]] = None) -> None:
        self.patterns = patterns or SECRET_PATTERNS

    def scan_text(self, text: str, filename: str = "<string>") -> SecretScanResult:
        """Scan text for secrets."""
        result = SecretScanResult()
        lines = text.split("\n")

        for line_num, line in enumerate(lines, start=1):
            for pattern, secret_type, message in self.patterns:
                for match in re.finditer(pattern, line):
                    result.add_match(SecretMatch(
                        file=filename,
                        line=line_num,
                        secret_type=secret_type,
                        message=message,
                        context=line.strip()[:100],
                    ))

        return result

    def scan_file(self, filepath: Path) -> SecretScanResult:
        """Scan a single file."""
        result = SecretScanResult()
        try:
            text = filepath.read_text(encoding="utf-8", errors="replace")
            file_result = self.scan_text(text, str(filepath))
            result.files_scanned = 1
            result.matches = file_result.matches
            result.passed = file_result.passed
        except Exception as e:
            result.passed = False
            result.add_match(SecretMatch(
                file=str(filepath),
                line=0,
                secret_type="<file_error>",
                message=f"Could not read file: {e}",
                context="",
            ))
        return result

    def scan_directory(self, directory: Path, extensions: Optional[Set[str]] = None) -> SecretScanResult:
        """Scan all files in a directory."""
        exts = extensions or SCAN_EXTENSIONS
        result = SecretScanResult()

        if not directory.exists():
            return result

        for filepath in directory.rglob("*"):
            if not filepath.is_file():
                continue
            if filepath.suffix.lower() not in exts:
                continue
            # Check ignore patterns
            str_path = str(filepath)
            if any(re.search(p, str_path) for p in IGNORE_PATTERNS):
                continue
            file_result = self.scan_file(filepath)
            result.files_scanned += file_result.files_scanned
            result.matches.extend(file_result.matches)
            if not file_result.passed:
                result.passed = False

        return result

    def to_json(self, result: SecretScanResult) -> str:
        """Convert result to JSON."""
        return json.dumps({
            "files_scanned": result.files_scanned,
            "passed": result.passed,
            "matches": [
                {
                    "file": m.file,
                    "line": m.line,
                    "secret_type": m.secret_type,
                    "message": m.message,
                    "context": m.context,
                }
                for m in result.matches
            ],
        }, indent=2)
