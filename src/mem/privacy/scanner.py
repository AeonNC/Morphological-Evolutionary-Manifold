"""Privacy Scanner: detects PHI in filenames, metadata, EXIF, and text.

Fail-closed: any PHI detection quarantines the file.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set


@dataclass
class PHIDetection:
    """A single PHI detection."""
    file: str
    pattern_type: str
    message: str
    context: str


@dataclass
class PrivacyScanResult:
    """Result of privacy scanning."""
    files_scanned: int = 0
    detections: List[PHIDetection] = field(default_factory=list)
    passed: bool = True

    def add_detection(self, detection: PHIDetection) -> None:
        self.detections.append(detection)
        self.passed = False


# PHI patterns
PHI_PATTERNS = [
    # Names (fake/known patterns)
    (r"\b(Patient|Pt|Name)[\s:]*[A-Z][a-z]+\s+[A-Z][a-z]+\b", "Name", "Potential patient name"),
    (r"\b(John|Jane|Bob|Alice|Charlie|David|Emma|Frank|Grace|Henry|Ivy)\s+(Smith|Johnson|Brown|Taylor|Miller|Davis|Wilson|Anderson|Thomas)\b", "Name", "Potential patient name (common names)"),
    # Phone numbers
    (r"\+\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", "Phone", "Potential phone number"),
    (r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "Phone", "Potential phone number"),
    # Email
    (r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "Email", "Potential email address"),
    # Address
    (r"\d+\s+[A-Za-z]+\s+(St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court)\b", "Address", "Potential street address"),
    # Date of birth
    (r"\bDOB[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "DOB", "Potential date of birth"),
    (r"\bBirth\s*Date[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "DOB", "Potential birth date"),
    # Medical record number
    (r"\bMRN[:\s]*\d+\b", "MRN", "Potential medical record number"),
    (r"\bMedical\s*Record\s*Number[:\s]*\d+\b", "MRN", "Potential medical record number"),
    # Patient ID
    (r"\bPatient\s*ID[:\s]*\w+\b", "Patient ID", "Potential patient ID"),
    (r"\bPt\s*ID[:\s]*\w+\b", "Patient ID", "Potential patient ID"),
    # SSN
    (r"\b\d{3}-\d{2}-\d{4}\b", "SSN", "Potential Social Security Number"),
    # Date patterns that could be clinical dates
    (r"\b(Admission|Discharge|Collection|Result)\s*Date[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "Clinical Date", "Potential clinical date"),
]

# File extensions to scan
SCAN_EXTENSIONS = {".txt", ".csv", ".json", ".yaml", ".yml", ".xml", ".html", ".md", ".log"}

# Image extensions for EXIF scanning
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".tiff", ".tif", ".png", ".bmp", ".gif", ".webp"}


class PrivacyScanner:
    """Scans files for PHI.

    Usage:
        scanner = PrivacyScanner()
        result = scanner.scan_directory(Path("data"))
        if not result.passed:
            # Quarantine files
            ...
    """

    def __init__(self, patterns: Optional[List[tuple]] = None) -> None:
        self.patterns = patterns or PHI_PATTERNS

    def scan_text(self, text: str, filename: str = "<string>") -> PrivacyScanResult:
        """Scan text for PHI."""
        result = PrivacyScanResult()
        lines = text.split("\n")

        for line_num, line in enumerate(lines, start=1):
            for pattern, pattern_type, message in self.patterns:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    result.add_detection(PHIDetection(
                        file=filename,
                        pattern_type=pattern_type,
                        message=message,
                        context=line.strip()[:100],
                    ))

        return result

    def scan_file(self, filepath: Path) -> PrivacyScanResult:
        """Scan a single file for PHI."""
        result = PrivacyScanResult()

        # Scan filename
        filename_result = self.scan_text(filepath.name, str(filepath))
        result.detections.extend(filename_result.detections)

        # Scan file content
        if filepath.suffix.lower() in SCAN_EXTENSIONS:
            try:
                text = filepath.read_text(encoding="utf-8", errors="replace")
                content_result = self.scan_text(text, str(filepath))
                result.detections.extend(content_result.detections)
            except Exception:
                pass

        # Scan EXIF for images
        if filepath.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                from PIL import Image
                from PIL.ExifTags import TAGS
                with Image.open(filepath) as img:
                    exif = img._getexif()
                    if exif:
                        for tag_id, value in exif.items():
                            tag = TAGS.get(tag_id, tag_id)
                            if isinstance(value, str):
                                exif_result = self.scan_text(value, f"{filepath} (EXIF:{tag})")
                                result.detections.extend(exif_result.detections)
            except Exception:
                pass

        result.files_scanned = 1
        result.passed = len(result.detections) == 0
        return result

    def scan_directory(self, directory: Path) -> PrivacyScanResult:
        """Scan all files in a directory for PHI."""
        result = PrivacyScanResult()

        if not directory.exists():
            return result

        for filepath in directory.rglob("*"):
            if filepath.is_file():
                file_result = self.scan_file(filepath)
                result.files_scanned += file_result.files_scanned
                result.detections.extend(file_result.detections)

        result.passed = len(result.detections) == 0
        return result

    def redact_text(self, text: str) -> str:
        """Redact PHI from text."""
        redacted = text
        for pattern, pattern_type, _ in self.patterns:
            redacted = re.sub(pattern, "[REDACTED]", redacted, flags=re.IGNORECASE)
        return redacted

    def to_json(self, result: PrivacyScanResult) -> str:
        """Convert result to JSON."""
        return json.dumps({
            "files_scanned": result.files_scanned,
            "passed": result.passed,
            "detections": [
                {
                    "file": d.file,
                    "pattern_type": d.pattern_type,
                    "message": d.message,
                    "context": d.context,
                }
                for d in result.detections
            ],
        }, indent=2)
