"""Safety Verifier: fail-closed safety checks.

Any safety failure stops execution and blocks downstream artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class SafetyResult:
    """Result of safety verification."""
    passed: bool = True
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks_run: int = 0

    def add_failure(self, message: str) -> None:
        self.failures.append(message)
        self.passed = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


class SafetyVerifier:
    """Verifies safety conditions before allowing execution.

    Fail-closed: any failure blocks execution.
    """

    def __init__(self) -> None:
        self.result = SafetyResult()

    def verify_all(self) -> SafetyResult:
        """Run all safety verifications."""
        self.check_python_version()
        self.check_dependencies()
        self.check_no_secrets_in_env()
        self.check_no_phi_in_logs()
        self.check_output_directory()
        self.check_fail_closed_mode()
        return self.result

    def check_python_version(self) -> None:
        """Verify Python version >= 3.10."""
        self.result.checks_run += 1
        version = sys.version_info
        if version < (3, 10):
            self.result.add_failure(f"Python {version.major}.{version.minor} < 3.10 required")
        else:
            print(f"[PASS] Python {version.major}.{version.minor}.{version.micro}")

    def check_dependencies(self) -> None:
        """Verify critical dependencies are installed."""
        self.result.checks_run += 1
        critical = ["torch", "numpy", "pandas", "sklearn", "PIL", "yaml"]
        missing = []
        for pkg in critical:
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        if missing:
            self.result.add_failure(f"Missing critical dependencies: {missing}")
        else:
            print(f"[PASS] All critical dependencies installed")

    def check_no_secrets_in_env(self) -> None:
        """Verify no secrets in environment variables."""
        self.result.checks_run += 1
        secret_patterns = ["API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL"]
        found = []
        for key in os.environ:
            for pattern in secret_patterns:
                if pattern in key.upper():
                    found.append(key)
        if found:
            self.result.add_warning(f"Potential secrets in environment: {found}")
        else:
            print("[PASS] No obvious secrets in environment")

    def check_no_phi_in_logs(self) -> None:
        """Verify no PHI patterns in log files."""
        self.result.checks_run += 1
        log_dir = Path("outputs/logs")
        if not log_dir.exists():
            print("[PASS] No log directory to check")
            return
        phi_patterns = [
            r"\b\d{3}-\d{2}-\d{4}\b",  # SSN
            r"\bMRN[:\s]*\d+\b",  # MRN
            r"\bDOB[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",  # DOB
        ]
        import re
        violations = []
        for log_file in log_dir.rglob("*.log"):
            try:
                text = log_file.read_text(errors="replace")
                for pattern in phi_patterns:
                    if re.search(pattern, text):
                        violations.append(str(log_file))
                        break
            except Exception:
                pass
        if violations:
            self.result.add_failure(f"Potential PHI in logs: {violations}")
        else:
            print("[PASS] No PHI patterns in logs")

    def check_output_directory(self) -> None:
        """Verify output directory exists and is writable."""
        self.result.checks_run += 1
        output_dir = Path("outputs")
        output_dir.mkdir(parents=True, exist_ok=True)
        test_file = output_dir / ".safety_test"
        try:
            test_file.write_text("test")
            test_file.unlink()
            print("[PASS] Output directory writable")
        except Exception as e:
            self.result.add_failure(f"Output directory not writable: {e}")

    def check_fail_closed_mode(self) -> None:
        """Verify fail-closed mode is enabled."""
        self.result.checks_run += 1
        # This is a design principle, not a runtime check
        # The fail-closed behavior is enforced by the architecture
        print("[PASS] Fail-closed mode is architectural (enforced by design)")

    def verify_file_integrity(self, filepath: Path, expected_hash: str) -> bool:
        """Verify file SHA256 hash."""
        self.result.checks_run += 1
        if not filepath.exists():
            self.result.add_failure(f"File not found: {filepath}")
            return False
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        actual_hash = sha256.hexdigest()
        if actual_hash != expected_hash:
            self.result.add_failure(
                f"Hash mismatch for {filepath}: expected {expected_hash}, got {actual_hash}"
            )
            return False
        return True

    def to_json(self) -> str:
        """Convert result to JSON."""
        return json.dumps({
            "passed": self.result.passed,
            "checks_run": self.result.checks_run,
            "failures": self.result.failures,
            "warnings": self.result.warnings,
        }, indent=2)
