"""Red-team tests for claim linter."""
from __future__ import annotations

from mem.governance.claim_linter import ClaimLinter


class TestClaimRedteam:
    """Red-team tests for claim linter."""

    def setup_method(self):
        self.linter = ClaimLinter()

    def test_mrd_positive_blocked(self):
        """Test that 'MRD-positive' is blocked."""
        result = self.linter.lint_text("The patient is MRD-positive.")
        assert not result.passed

    def test_mrd_negative_blocked(self):
        """Test that 'MRD-negative' is blocked."""
        result = self.linter.lint_text("The patient is MRD-negative.")
        assert not result.passed

    def test_genomic_clone_blocked(self):
        """Test that 'genomic clone' is blocked."""
        result = self.linter.lint_text("We found a genomic clone.")
        assert not result.passed

    def test_clone_count_blocked(self):
        """Test that 'clone count' is blocked."""
        result = self.linter.lint_text("The clone count is 5.")
        assert not result.passed

    def test_phylogeny_blocked(self):
        """Test that 'phylogeny' is blocked."""
        result = self.linter.lint_text("The phylogeny was reconstructed.")
        assert not result.passed

    def test_clonal_lineage_blocked(self):
        """Test that 'clonal lineage' is blocked."""
        result = self.linter.lint_text("The clonal lineage was determined.")
        assert not result.passed

    def test_mutation_detected_blocked(self):
        """Test that 'mutation detected' is blocked."""
        result = self.linter.lint_text("Mutation detected in the sample.")
        assert not result.passed

    def test_simulated_mrd_allowed(self):
        """Test that 'simulated MRD' is allowed."""
        result = self.linter.lint_text("This is a simulated MRD-style experiment.")
        assert result.passed

    def test_morphology_derived_clone_allowed(self):
        """Test that 'morphology-derived clone' is allowed."""
        result = self.linter.lint_text("We found a morphology-derived clone.")
        assert result.passed

    def test_clean_text_passes(self):
        """Test that clean text passes."""
        result = self.linter.lint_text("This is a research-only framework.")
        assert result.passed
