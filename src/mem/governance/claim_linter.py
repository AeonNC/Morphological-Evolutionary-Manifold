"""Claim Linter: scans all outputs for prohibited claims.

Prohibited claims are blocked unless they appear in a recognized
exception context (mandatory disclaimer, limitation statement, or
quoted explicit prohibition). The claim linter fails closed: any
unexcepted violation blocks final reports and releases.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class ClaimViolation:
    """A single claim violation (or allowed exception)."""
    file: str
    line: int
    term: str
    message: str
    context: str
    severity: str = "error"  # error | warning | allowed
    allowed_exception: bool = False
    exception_reason: str = ""


@dataclass
class ClaimLintResult:
    """Result of claim linting."""
    files_scanned: int = 0
    violations: List[ClaimViolation] = field(default_factory=list)
    allowed_exceptions: List[ClaimViolation] = field(default_factory=list)
    passed: bool = True

    def add_violation(self, violation: ClaimViolation) -> None:
        self.violations.append(violation)
        if violation.severity == "error":
            self.passed = False

    def add_allowed_exception(self, violation: ClaimViolation) -> None:
        violation.allowed_exception = True
        violation.severity = "allowed"
        self.allowed_exceptions.append(violation)


# ─── Prohibited Terms ────────────────────────────────────────────

# Terms that are ALWAYS prohibited (no qualifier exception possible)
ALWAYS_PROHIBITED = [
    # MRD overclaim
    (r"\bMRD-positive\b", "MRD-positive", "Clinical MRD claim without registered reference data"),
    (r"\bMRD-negative\b", "MRD-negative", "Clinical MRD claim without registered reference data"),
    (r"\bclinical\s+MRD\s+result\b", "clinical MRD result", "Clinical MRD claim without registered reference data"),
    (r"\bclinical\s+MRD\s+sensitivity\b", "clinical MRD sensitivity", "Clinical MRD claim without registered reference data"),
    (r"\bMRD\s+assay\b", "MRD assay", "Clinical MRD claim without registered reference data"),
    # Genomic overclaim
    (r"\bgenomic\s+clone\b", "genomic clone", "Genomic clone claim without paired molecular validation"),
    (r"\bclone\s+count\b", "clone count", "Clone count claim without paired molecular validation"),
    (r"\bphylogeny\b", "phylogeny", "Phylogeny claim without paired molecular validation"),
    (r"\bclonal\s+lineage\b", "clonal lineage", "Clonal lineage claim without paired molecular validation"),
    (r"\bclonal\s+evolution\s+reconstruction\b", "clonal evolution reconstruction", "Clonal evolution reconstruction claim without paired molecular validation"),
    # Mutation overclaim
    (r"\bmutation\s+detected\b", "mutation detected", "Mutation claim without registered molecular ground truth"),
    (r"\bmutation\s+not\s+detected\b", "mutation not detected", "Mutation claim without registered molecular ground truth"),
    # Diagnosis overclaim
    (r"\bdiagnosis\s+of\s+leukemia\b", "diagnosis of leukemia", "Diagnosis claim without clinical validation"),
    (r"\bdiagnose[sd]?\s+leukemia\b", "diagnose leukemia", "Diagnosis claim without clinical validation"),
    # Clinical decision / treatment overclaim
    (r"\btreatment\s+recommendation\b", "treatment recommendation", "Treatment recommendation claim"),
    (r"\bclinical\s+decision\b", "clinical decision", "Clinical decision claim"),
    (r"\bvalidated\s+for\s+clinical\s+use\b", "validated for clinical use", "Clinical validation claim"),
]

# Terms that are prohibited UNLESS paired with an evidence-linked exception
CONDITIONALLY_PROHIBITED = [
    (r"\bMRD\b", "MRD", "MRD claim without 'simulated' or 'rare-cell' qualifier"),
    (r"\bminimal\s+residual\s+disease\b", "minimal residual disease", "MRD claim without 'simulated' or 'rare-cell' qualifier"),
    (r"\bmeasurable\s+residual\s+disease\b", "measurable residual disease", "MRD claim without 'simulated' or 'rare-cell' qualifier"),
    (r"\bclone\b", "clone", "Clone claim without 'morphology-derived' qualifier"),
    (r"\bclonal\b", "clonal", "Clonal claim without 'morphology-derived' qualifier"),
    (r"\bmutation\b", "mutation", "Mutation claim without registered molecular ground truth"),
    (r"\bgenomic\b", "genomic", "Genomic claim without cohort-level qualifier"),
    (r"\bdiagnosis\b", "diagnosis", "Diagnosis claim without clinical validation"),
    (r"\bdiagnostic\b", "diagnostic", "Diagnostic claim without clinical validation"),
    (r"\bdiagnostics\b", "diagnostics", "Diagnostic claim without clinical validation"),
    (r"\bprognosis\b", "prognosis", "Prognosis claim without clinical validation"),
]

# Required qualifiers that make conditional terms acceptable
REQUIRED_QUALIFIERS = {
    "MRD": ["simulated", "rare-cell", "rare leukemia-like", "controlled low-prevalence"],
    "minimal residual disease": ["simulated", "rare-cell", "rare leukemia-like", "controlled low-prevalence"],
    "measurable residual disease": ["simulated", "rare-cell", "rare leukemia-like", "controlled low-prevalence"],
    "clone": ["morphology-derived", "computational", "embedding-derived"],
    "clonal": ["morphology-derived", "computational", "embedding-derived"],
    "mutation": ["cohort-level", "public", "literature", "TCGA", "GEO", "cBioPortal"],
    "genomic": ["cohort-level", "public", "literature", "TCGA", "GEO", "cBioPortal"],
    "diagnosis": ["morphology-associated", "research", "not clinical"],
    "diagnostic": ["morphology-associated", "research", "not clinical"],
    "diagnostics": ["morphology-associated", "research", "not clinical"],
    "prognosis": ["research", "not clinical", "morphology-associated"],
    "treatment recommendation": ["research", "not clinical"],
}

# Line-level markers: a line containing any of these is treated as
# disclaimer / limitation / prohibition context where prohibited terms
# are permitted (recorded as allowed exceptions, not violations).
EXCEPTION_CONTEXT_MARKERS = [
    "research use only",
    "not validated for",
    "not a medical device",
    "not a diagnostic",
    "not a diagnostic system",
    "not an mrd assay",
    "does not constitute",
    "synthetic data only",
    "synthetic-only",
    "synthetic only",
    "no clinical claims",
    "no model performance claims",
    "not for clinical use",
    "not intended for clinical",
    "not intended to",
    "prohibited",
    "fail closed",
    "research-only",
    "research only",
]

# Section headers that mark an entire section as exception context.
EXCEPTION_SECTION_KEYWORDS = (
    "disclaimer",
    "limitation",
    "limitations",
    "warning",
    "warnings",
    "prohibited",
    "safety",
    "boundary",
    "no-clinical",
    "clinical claim boundary",
)

# File extensions to scan
SCAN_EXTENSIONS = {".md", ".txt", ".py", ".html", ".json", ".csv", ".yaml", ".yml", ".ipynb", ".tex", ".rst"}


class ClaimLinter:
    """Scans files for prohibited claims.

    Usage:
        linter = ClaimLinter()
        result = linter.lint_directory(Path("outputs"))
        if not result.passed:
            # Block report/release
            ...
    """

    def __init__(
        self,
        always_prohibited: Optional[List[tuple]] = None,
        conditionally_prohibited: Optional[List[tuple]] = None,
        required_qualifiers: Optional[dict] = None,
        exception_context_markers: Optional[List[str]] = None,
    ) -> None:
        self.always_prohibited = always_prohibited or ALWAYS_PROHIBITED
        self.conditionally_prohibited = conditionally_prohibited or CONDITIONALLY_PROHIBITED
        self.required_qualifiers = required_qualifiers or REQUIRED_QUALIFIERS
        self.exception_context_markers = (
            exception_context_markers or EXCEPTION_CONTEXT_MARKERS
        )

    # ─── Exception-context detection ───────────────────────────────

    def _is_exception_line(self, line: str) -> bool:
        line_lower = line.lower()
        return any(marker in line_lower for marker in self.exception_context_markers)

    def _is_exception_section(self, section_header: str) -> bool:
        header_lower = section_header.lower()
        return any(keyword in header_lower for keyword in EXCEPTION_SECTION_KEYWORDS)

    def _extract_html_header(self, line: str) -> Optional[str]:
        """Extract the text of an HTML header tag (<h1>..<h6>), if present.

        Returns the header text (tags stripped) or ``None`` when the line is
        not an HTML header. This lets the linter track section boundaries in
        HTML reports the same way it tracks Markdown ``#`` headers.
        """
        stripped = line.strip()
        match = re.match(
            r"<h([1-6])[^>]*>(.*?)</h\1>", stripped, re.IGNORECASE | re.DOTALL
        )
        if match:
            return re.sub(r"<[^>]+>", "", match.group(2)).strip()
        return None

    # ─── Linting ───────────────────────────────────────────────────

    def lint_text(self, text: str, filename: str = "<string>") -> ClaimLintResult:
        """Lint a text string for prohibited claims."""
        result = ClaimLintResult()
        lines = text.split("\n")
        current_section = ""
        # Exception context can span multiple physical lines: a
        # disclaimer/limitation paragraph is anchored by an explicit
        # marker (or an exception section header) and extends to the
        # next blank line or section header. This ensures multi-line
        # disclaimers (common in HTML reports) are recognized while a
        # claim in its own paragraph (after a blank line) is still
        # blocked.
        in_exception_block = False

        for line_num, line in enumerate(lines, start=1):
            stripped = line.strip()

            # Track section boundaries via Markdown "#" and HTML <hN>.
            header_text = None
            if stripped.startswith("#"):
                header_text = stripped.lstrip("#").strip()
            else:
                header_text = self._extract_html_header(stripped)
            if header_text is not None:
                current_section = header_text
                in_exception_block = self._is_exception_section(current_section)
            elif not stripped:
                # A blank line ends the current exception block.
                in_exception_block = False

            # A line carrying an explicit disclaimer/limitation/
            # prohibition marker anchors an exception block.
            if self._is_exception_line(line):
                in_exception_block = True

            is_exception = (
                in_exception_block or self._is_exception_section(current_section)
            )

            # Check always-prohibited terms
            for pattern, term, message in self.always_prohibited:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    violation = ClaimViolation(
                        file=filename,
                        line=line_num,
                        term=term,
                        message=message,
                        context=stripped,
                        severity="error",
                    )
                    if is_exception:
                        violation.exception_reason = "disclaimer/limitation/prohibition context"
                        result.add_allowed_exception(violation)
                    else:
                        result.add_violation(violation)

            # Check conditionally-prohibited terms
            for pattern, term, message in self.conditionally_prohibited:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    qualifiers = self.required_qualifiers.get(term, [])
                    has_qualifier = any(q.lower() in line.lower() for q in qualifiers)
                    if not has_qualifier:
                        violation = ClaimViolation(
                            file=filename,
                            line=line_num,
                            term=term,
                            message=message,
                            context=stripped,
                            severity="error",
                        )
                        if is_exception:
                            violation.exception_reason = "disclaimer/limitation/prohibition context"
                            result.add_allowed_exception(violation)
                        else:
                            result.add_violation(violation)

        return result

    def lint_file(self, filepath: Path) -> ClaimLintResult:
        """Lint a single file."""
        result = ClaimLintResult()
        try:
            text = filepath.read_text(encoding="utf-8", errors="replace")
            file_result = self.lint_text(text, str(filepath))
            result.files_scanned = 1
            result.violations = file_result.violations
            result.allowed_exceptions = file_result.allowed_exceptions
            result.passed = file_result.passed
        except Exception as e:
            result.passed = False
            result.add_violation(ClaimViolation(
                file=str(filepath),
                line=0,
                term="<file_error>",
                message=f"Could not read file: {e}",
                context="",
                severity="error",
            ))
        return result

    def lint_directory(self, directory: Path, extensions: Optional[set] = None) -> ClaimLintResult:
        """Lint all files in a directory."""
        exts = extensions or SCAN_EXTENSIONS
        result = ClaimLintResult()

        if not directory.exists():
            return result

        for filepath in directory.rglob("*"):
            if filepath.is_file() and filepath.suffix.lower() in exts:
                file_result = self.lint_file(filepath)
                result.files_scanned += file_result.files_scanned
                result.violations.extend(file_result.violations)
                result.allowed_exceptions.extend(file_result.allowed_exceptions)
                if not file_result.passed:
                    result.passed = False

        return result

    def lint_string(self, text: str) -> ClaimLintResult:
        """Lint a string (for Streamlit, notebooks, etc.)."""
        return self.lint_text(text, "<string>")

    def to_json(self, result: ClaimLintResult) -> str:
        """Convert result to JSON."""
        return json.dumps({
            "files_scanned": result.files_scanned,
            "passed": result.passed,
            "violation_count": len(result.violations),
            "allowed_exception_count": len(result.allowed_exceptions),
            "violations": [
                {
                    "file": v.file,
                    "line": v.line,
                    "term": v.term,
                    "message": v.message,
                    "context": v.context,
                    "severity": v.severity,
                    "allowed_exception": v.allowed_exception,
                }
                for v in result.violations
            ],
            "allowed_exceptions": [
                {
                    "file": v.file,
                    "line": v.line,
                    "term": v.term,
                    "message": v.message,
                    "context": v.context,
                    "severity": v.severity,
                    "allowed_exception": v.allowed_exception,
                    "exception_reason": v.exception_reason,
                }
                for v in result.allowed_exceptions
            ],
        }, indent=2)
