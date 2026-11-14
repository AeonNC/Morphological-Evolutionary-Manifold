"""Unit tests for the environment preflight check.

Covers the Stage 1 contract requirement that a missing *optional*
dependency group must be reported but must not break the check, while
a missing *core* dependency must be reported as blocking.
"""
from __future__ import annotations

from mem.governance.environment import (
    DEPENDENCY_GROUPS,
    check_environment,
)


class TestEnvironmentPreflight:
    def test_runs_without_any_heavy_dependency(self):
        """check_environment() must succeed even if torch/cv2/etc. are
        entirely absent — it only probes importability, never imports
        the heavy packages themselves."""
        report = check_environment()
        assert report.python_version
        assert report.platform
        assert "core" in report.group_status

    def test_missing_optional_group_is_not_blocking(self, monkeypatch):
        """A missing optional group (e.g. detection) must be reported
        in missing_optional_groups but must NOT set blocking=True."""
        import mem.governance.environment as env_mod

        def fake_installed(name: str) -> bool:
            # Simulate every core module present, every detection
            # module absent.
            return name not in DEPENDENCY_GROUPS["detection"]

        monkeypatch.setattr(env_mod, "_module_installed", fake_installed)
        report = env_mod.check_environment()
        assert "detection" in report.missing_optional_groups
        assert report.missing_core == []
        assert report.blocking is False

    def test_missing_core_dependency_is_blocking(self, monkeypatch):
        """A missing CORE dependency must set blocking=True — this is
        the 'actionable failure' the contract requires for missing
        required runtime dependencies."""
        import mem.governance.environment as env_mod

        def fake_installed(name: str) -> bool:
            return name != "numpy"

        monkeypatch.setattr(env_mod, "_module_installed", fake_installed)
        report = env_mod.check_environment()
        assert "numpy" in report.missing_core
        assert report.blocking is True

    def test_strict_mode_blocks_on_out_of_range_python(self, monkeypatch):
        """--strict must also fail on an out-of-range Python version,
        even when every core dependency is present."""
        import mem.governance.environment as env_mod

        monkeypatch.setattr(env_mod, "_module_installed", lambda name: True)
        monkeypatch.setattr(env_mod, "SUPPORTED_PYTHON_MIN", (99, 0))

        lenient = env_mod.check_environment(strict=False)
        assert lenient.python_in_supported_range is False
        assert lenient.blocking is False

        strict = env_mod.check_environment(strict=True)
        assert strict.python_in_supported_range is False
        assert strict.blocking is True

    def test_dependency_groups_cover_expected_names(self):
        """Guards against silently dropping a group when editing
        DEPENDENCY_GROUPS (keep in sync with pyproject.toml extras)."""
        assert set(DEPENDENCY_GROUPS.keys()) == {
            "core", "detection", "representation", "topology", "application",
        }
