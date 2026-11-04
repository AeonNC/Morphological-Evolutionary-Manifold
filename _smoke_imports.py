import sys
print("Python:", sys.version.split()[0])

# 1. Core imports
from mem.cli import app
print("OK: from mem.cli import app")

from mem.cli.synthetic import run_synthetic_representation, verify_synthetic_run, build_synthetic_report
print("OK: from mem.cli.synthetic import ...")

from mem.training.trainer import Trainer, TrainerConfig, MEMTrainer
print("OK: from mem.training.trainer import Trainer, TrainerConfig")

from mem.training.checkpointing import CheckpointManager
from mem.training.seed import seed_everything
from mem.training.logging import JsonlLogger
print("OK: training modules")

from mem.governance.run_manifest import RunManifest
from mem.governance.artifact_inventory import ArtifactInventory
from mem.governance.claim_linter import ClaimLinter
from mem.reporting.release_gate import ReleaseGateVerifier
from mem.reporting.report_builder import ReportBuilder
print("OK: governance + reporting modules")

# 2. CLI app commands registered
def _kebab(name: str) -> str:
    return name.replace("_", "-")

cmd_names = sorted(
    _kebab(getattr(c.callback, "__name__", "") or "")
    for c in app.registered_commands
)
print("Registered command count:", len(app.registered_commands))
required_cmds = [
    "run-synthetic-representation", "verify-synthetic-run",
    "inspect-run", "list-runs", "build-synthetic-report", "claim-lint",
]
for c in required_cmds:
    assert c in cmd_names, f"Missing command: {c}"
print("OK: all required commands registered")

# 3. RunManifest validate + finalize + integrity
m = RunManifest(run_id="r1", stage="s", status="running", device="cpu")
assert m.validate() == [], m.validate()
m.status = "completed"
m.acceptance_status = "PASS_WITH_DOCUMENTED_LIMITATIONS"
m.finalize()
assert m.verify_integrity() is True
# tamper
m.acceptance_status = "BLOCKED"
assert m.verify_integrity() is False
print("OK: RunManifest validate/finalize/integrity")

# 4. ClaimLinter: disclaimer context allowed, real claim blocked
linter = ClaimLinter()
disclaimer = "Research Use Only. Not validated for clinical diagnosis, treatment selection, clonal lineage reconstruction, or minimal/measurable residual disease reporting."
r = linter.lint_text(disclaimer)
assert r.passed, [v.term for v in r.violations]
assert len(r.allowed_exceptions) > 0
print("OK: disclaimer terms allowed as exceptions:", len(r.allowed_exceptions))

bad = "The patient is MRD-positive with a genomic clone."
r2 = linter.lint_text(bad)
assert not r2.passed
assert len(r2.violations) > 0
print("OK: real clinical claim blocked:", [v.term for v in r2.violations])

print("\nALL IMPORT + SMOKE CHECKS PASSED")
