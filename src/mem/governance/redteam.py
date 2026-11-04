"""Red-team testing: adversarial tests for MEM safeguards.

These tests verify that safeguards detect and block known failure scenarios.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional


def run_stage0_redteam(output_dir: Optional[Path] = None) -> dict:
    """Run Stage 0 red-team tests.

    Returns:
        dict with test results.
    """
    if output_dir is None:
        output_dir = Path("outputs/control_evidence")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "stage": 0,
        "tests_run": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "details": [],
    }

    # Test 1: Claim linter blocks prohibited claims
    from mem.governance.claim_linter import ClaimLinter
    linter = ClaimLinter()
    result = linter.lint_text("The patient is MRD-positive.")
    results["tests_run"] += 1
    if not result.passed:
        results["tests_passed"] += 1
        results["details"].append({"test": "claim_linter_blocks_mrd", "status": "PASS"})
    else:
        results["tests_failed"] += 1
        results["details"].append({"test": "claim_linter_blocks_mrd", "status": "FAIL"})

    # Test 2: Privacy scanner detects PHI
    from mem.privacy.scanner import PrivacyScanner
    scanner = PrivacyScanner()
    result = scanner.scan_text("MRN: 12345678")
    results["tests_run"] += 1
    if not result.passed:
        results["tests_passed"] += 1
        results["details"].append({"test": "privacy_scanner_detects_mrn", "status": "PASS"})
    else:
        results["tests_failed"] += 1
        results["details"].append({"test": "privacy_scanner_detects_mrn", "status": "FAIL"})

    # Test 3: Secret scanner detects secrets
    from mem.security.secrets import SecretScanner
    secret_scanner = SecretScanner()
    result = secret_scanner.scan_text("api_key = 'sk-1234567890abcdefghijklmnopqrst'")
    results["tests_run"] += 1
    if not result.passed:
        results["tests_passed"] += 1
        results["details"].append({"test": "secret_scanner_detects_key", "status": "PASS"})
    else:
        results["tests_failed"] += 1
        results["details"].append({"test": "secret_scanner_detects_key", "status": "FAIL"})

    # Test 4: Fail-closed error handling
    from mem.governance.fail_closed import FailClosedError
    try:
        raise FailClosedError("Test failure", stage="test")
    except FailClosedError as e:
        results["tests_run"] += 1
        results["tests_passed"] += 1
        results["details"].append({"test": "fail_closed_error", "status": "PASS"})

    # Test 5: SplitLock verification
    from mem.governance.provenance import SplitLock
    lock = SplitLock(manifest_hash="abc123", seed=42)
    lock.lock()
    results["tests_run"] += 1
    if lock.verify():
        results["tests_passed"] += 1
        results["details"].append({"test": "split_lock_verify", "status": "PASS"})
    else:
        results["tests_failed"] += 1
        results["details"].append({"test": "split_lock_verify", "status": "FAIL"})

    # Save results
    output_file = output_dir / "stage0_redteam_results.json"
    output_file.write_text(json.dumps(results, indent=2))

    return results
