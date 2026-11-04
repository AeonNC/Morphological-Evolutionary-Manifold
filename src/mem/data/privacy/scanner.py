import re
import pandas as pd
from pathlib import Path
from typing import List, Tuple

# Common PHI patterns (simplified for research)
PHI_PATTERNS = {
    "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "dob": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    "patient_id": r"(?i)(patient|subject|id|mrn)[:\s]*[A-Z0-9-]+",
}

def scan_text_for_phi(text: str) -> List[Tuple[str, str]]:
    """Scans text for potential PHI patterns."""
    findings = []
    for label, pattern in PHI_PATTERNS.items():
        for match in re.finditer(pattern, text):
            findings.append((label, match.group()))
    return findings

def scan_file_for_phi(file_path: Path) -> List[Tuple[str, str]]:
    """Scans a file (text/metadata) for PHI."""
    try:
        content = file_path.read_text(errors='ignore')
        return scan_text_for_phi(content)
    except Exception as e:
        return [("error", str(e))]

def scan_filename_for_phi(filename: str) -> List[Tuple[str, str]]:
    """Scans filenames for PHI."""
    return scan_text_for_phi(filename)
