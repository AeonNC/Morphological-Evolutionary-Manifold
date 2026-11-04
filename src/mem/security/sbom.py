"""SBOM Generator: Software Bill of Materials.

Generates SBOM for dependency tracking and vulnerability management.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class SBOMPackage:
    """A single package in the SBOM."""
    name: str
    version: str
    license: str = "unknown"
    hash: str = ""
    vulnerabilities: List[str] = field(default_factory=list)


@dataclass
class SBOM:
    """Software Bill of Materials."""
    generated_at: str = ""
    tool: str = "mem-sbom"
    packages: List[SBOMPackage] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "tool": self.tool,
            "packages": [asdict(p) for p in self.packages],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class SBOMGenerator:
    """Generates Software Bill of Materials."""

    def generate(self) -> SBOM:
        """Generate SBOM from installed packages."""
        from datetime import datetime

        sbom = SBOM(generated_at=datetime.utcnow().isoformat())

        # Get installed packages
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "list", "--format=json"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                packages = json.loads(result.stdout)
                for pkg in packages:
                    sbom.packages.append(SBOMPackage(
                        name=pkg["name"],
                        version=pkg["version"],
                    ))
        except Exception:
            pass

        return sbom

    def save(self, sbom: SBOM, path: Path) -> None:
        """Save SBOM to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sbom.to_json())

    def check_vulnerabilities(self, sbom: SBOM) -> List[str]:
        """Check for known vulnerabilities using pip-audit."""
        vulnerabilities = []
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip_audit", "--format=json"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode == 0:
                audit_result = json.loads(result.stdout)
                for vuln in audit_result.get("dependencies", []):
                    for v in vuln.get("vulns", []):
                        vulnerabilities.append(
                            f"{vuln['name']} {vuln['version']}: {v['id']} - {v.get('description', '')}"
                        )
        except Exception:
            pass
        return vulnerabilities
