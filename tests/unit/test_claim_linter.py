"""Unit tests for claim linter."""
from __future__ import annotations

from pathlib import Path

from mem.governance.claim_linter import ClaimLinter, ClaimViolation


class TestClaimLinter:
    """Test claim linter functionality."""

    def setup_method(self):
        self.linter = ClaimLinter()

    def test_clean_text_passes(self):
        """Test that clean text passes linting."""
        text = "This is a research-only computational framework for morphology analysis."
        result = self.linter.lint_text(text)
        assert result.passed
        assert len(result.violations) == 0

    def test_mrd_positive_blocked(self):
        """Test that 'MRD-positive' is blocked."""
        text = "The patient is MRD-positive."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "MRD-positive" for v in result.violations)

    def test_mrd_negative_blocked(self):
        """Test that 'MRD-negative' is blocked."""
        text = "The patient is MRD-negative."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "MRD-negative" for v in result.violations)

    def test_genomic_clone_blocked(self):
        """Test that 'genomic clone' is blocked."""
        text = "We identified a genomic clone in the sample."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "genomic clone" for v in result.violations)

    def test_clone_count_blocked(self):
        """Test that 'clone count' is blocked."""
        text = "The clone count was 5."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "clone count" for v in result.violations)

    def test_phylogeny_blocked(self):
        """Test that 'phylogeny' is blocked."""
        text = "The phylogeny of the clones was reconstructed."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "phylogeny" for v in result.violations)

    def test_clonal_lineage_blocked(self):
        """Test that 'clonal lineage' is blocked."""
        text = "The clonal lineage was determined."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "clonal lineage" for v in result.violations)

    def test_mutation_detected_blocked(self):
        """Test that 'mutation detected' is blocked."""
        text = "Mutation detected in the sample."
        result = self.linter.lint_text(text)
        assert not result.passed
        assert any(v.term == "mutation detected" for v in result.violations)

    def test_simulated_mrd_allowed(self):
        """Test that 'simulated MRD' is allowed."""
        text = "This is a simulated MRD-style rare-cell detection experiment."
        result = self.linter.lint_text(text)
        assert result.passed

    def test_morphology_derived_clone_allowed(self):
        """Test that 'morphology-derived clone' is allowed."""
        text = "We identified a morphology-derived clone in the embedding space."
        result = self.linter.lint_text(text)
        assert result.passed

    def test_lint_file(self, tmp_path):
        """Test linting a file."""
        test_file = tmp_path / "test.md"
        test_file.write_text("# Research Report\n\nThis is MRD-positive.")
        result = self.linter.lint_file(test_file)
        assert not result.passed
        assert result.files_scanned == 1

    def test_lint_directory(self, tmp_path):
        """Test linting a directory."""
        (tmp_path / "clean.md").write_text("Clean research text.")
        (tmp_path / "bad.md").write_text("This is MRD-positive.")
        result = self.linter.lint_directory(tmp_path)
        assert not result.passed
        assert result.files_scanned == 2

    def test_to_json(self):
        """Test JSON serialization."""
        text = "The patient is MRD-positive."
        result = self.linter.lint_text(text)
        json_str = self.linter.to_json(result)
        assert "MRD-positive" in json_str
        assert '"passed": false' in json_str
