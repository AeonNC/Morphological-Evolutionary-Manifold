"""Environment preflight checks.

Reports the actual Python version/platform and which of MEM's
dependency groups (core, detection, representation, topology,
application) are importable in the *current* environment — without
importing any heavy/optional package itself. Detection uses
``importlib.util.find_spec``, which can answer "is this importable"
without triggering the import (and its side effects, e.g. CUDA init).

This module backs the ``mem env-preflight`` CLI command and is the
single source of truth for what counts as a MEM dependency group (see
``pyproject.toml``'s ``[project.optional-dependencies]``, which must be
kept in sync with ``DEPENDENCY_GROUPS`` below).
"""
from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass, field
from importlib.util import find_spec
from typing import Dict, List

# Keep in sync with pyproject.toml's requires-python = ">=3.10,<3.12".
SUPPORTED_PYTHON_MIN = (3, 10)
SUPPORTED_PYTHON_MAX_EXCLUSIVE = (3, 12)

# Keep in sync with pyproject.toml's [project.optional-dependencies].
# Keys are distribution concepts; values are the *import* names actually
# probed (which can differ from the PyPI package name, e.g.
# opencv-python -> cv2, scikit-learn -> sklearn).
DEPENDENCY_GROUPS: Dict[str, List[str]] = {
    "core": [
        "numpy", "pandas", "scipy", "sklearn", "pydantic",
        "yaml", "typer", "rich", "tqdm", "PIL",
    ],
    "detection": [
        "torch", "torchvision", "cv2", "ultralytics",
        "albumentations", "skimage", "imagehash",
    ],
    "representation": ["torch", "torchvision", "timm", "transformers", "datasets"],
    "topology": ["gudhi", "umap", "hdbscan", "networkx"],
    "application": ["streamlit", "matplotlib", "seaborn", "plotly"],
}


def _module_installed(name: str) -> bool:
    """Return True if ``name`` is importable, without importing it."""
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


@dataclass
class EnvironmentReport:
    """Structured, machine-readable preflight result.

    ``blocking`` is True only when a *core* dependency is missing —
    i.e. the CLI/schemas/security/privacy/governance baseline cannot
    run. A missing optional group (detection/representation/topology/
    application) or an out-of-range Python version is reported but is
    non-blocking by default; pass ``strict=True`` to also treat an
    out-of-range Python version as blocking (recommended for CI).
    """

    python_version: str
    python_in_supported_range: bool
    platform: str
    group_status: Dict[str, Dict[str, bool]] = field(default_factory=dict)
    missing_core: List[str] = field(default_factory=list)
    missing_optional_groups: List[str] = field(default_factory=list)
    blocking: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def check_environment(strict: bool = False) -> EnvironmentReport:
    """Run the environment preflight check.

    Args:
        strict: if True, an out-of-range Python version also sets
            ``blocking=True`` (in addition to missing core deps).
    """
    vi = sys.version_info
    in_range = (
        (vi.major, vi.minor) >= SUPPORTED_PYTHON_MIN
        and (vi.major, vi.minor) < SUPPORTED_PYTHON_MAX_EXCLUSIVE
    )

    group_status: Dict[str, Dict[str, bool]] = {
        group: {module: _module_installed(module) for module in modules}
        for group, modules in DEPENDENCY_GROUPS.items()
    }

    missing_core = [m for m, ok in group_status["core"].items() if not ok]
    missing_optional_groups = [
        group
        for group, modules in group_status.items()
        if group != "core" and not all(modules.values())
    ]

    blocking = bool(missing_core) or (strict and not in_range)

    return EnvironmentReport(
        python_version=platform.python_version(),
        python_in_supported_range=in_range,
        platform=platform.platform(),
        group_status=group_status,
        missing_core=missing_core,
        missing_optional_groups=missing_optional_groups,
        blocking=blocking,
    )
