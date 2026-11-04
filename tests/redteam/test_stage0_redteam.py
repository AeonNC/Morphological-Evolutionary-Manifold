"""Stage 0 red-team tests."""
from __future__ import annotations

from pathlib import Path

from mem.governance.redteam import run_stage0_redteam


class TestStage0Redteam:
    """Test Stage 0 red-team functionality."""

    def test_run_stage0_redteam(self, tmp_path):
        """Test running Stage 0 red-team tests."""
        results = run_stage0_redteam(tmp_path)
        assert results["tests_run"] > 0
        assert results["tests_passed"] > 0
        assert results["tests_failed"] == 0

    def test_redteam_output_saved(self, tmp_path):
        """Test that red-team results are saved."""
        run_stage0_redteam(tmp_path)
        output_file = tmp_path / "stage0_redteam_results.json"
        assert output_file.exists()
