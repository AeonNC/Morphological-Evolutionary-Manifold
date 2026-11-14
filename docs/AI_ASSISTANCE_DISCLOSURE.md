# AI-Assistance Disclosure and Author Review Checklist

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

## Disclosure

Every Stage 0-10 artifact under `docs/`, every code change under `src/mem/`, `tests/`, `scripts/`, and `notebooks/` touched since this project's Stage 0 audit, and every line of this document, was produced by an AI coding agent (Claude, operating under a written "Shared Project Contract" supplied by the human requester) working stage-by-stage against the cloned repository at `https://github.com/AeonNC/Morphological-Evolutionary-Manifold.git`, commit `ba27461`.

This is disclosed, not hidden, for a specific reason the project's own history demonstrates: this same AI-driven process found **eight separate instances**, across Stages 0-10, of code or documentation that was fabricated, mocked, or had never actually executed despite being presented (by an *earlier* AI-generated pass over this same repository, before this contract existed) as if it worked. See `docs/stages/STAGE_10_REPORT.md`'s "Project-Wide Integrity Summary" for the full list. An AI agent is not immune to producing exactly this kind of defect; the contract's repeated "verify, don't assume it works" instruction, and the fact that each stage was told explicitly not to trust the stage before it, is the only reason these were caught at all. The same skepticism must be applied to this disclosure and to every other document in `docs/`.

## What a human has NOT yet done

- **No human has reviewed any individual code change line-by-line.** Each stage's work was performed by an agent, reported back to a session coordinator (also an AI), and relayed to the human requester as a summary. The human has seen summaries and spot-checked some test-count claims, not full diffs.
- **No human has reviewed or approved any scientific claim** in this repository as suitable for a thesis, manuscript, or presentation. `docs/MANUSCRIPT_TEMPLATE.md` remains explicitly empty of results for this reason.
- **No human-authored `HumanReview` record exists** anywhere in this project's data (the schema for one exists — `mem.knowledge_graph.schema.HumanReview`, `mem.governance.gates` — but zero real instances have been created, only synthetic test fixtures).
- **No independent security review** of the newly-added code (schema validation, archive-extraction guards, PHI scanning, checkpoint-integrity checks) has been performed by anyone other than the agent that wrote it.

## Required author review checklist (before any claim leaves this repository)

A human author must complete this checklist — ticking it off in a commit message or a dated note in this file — before:
- citing any number from this repository in a manuscript, thesis, or presentation,
- enabling any CLI command currently marked `NOT_STARTED`/fail-closed,
- deploying `mem/app/app.py` anywhere beyond a local research machine,
- treating any `SYNTHETIC_VALIDATED` status as sufficient for a scientific conclusion.

- [ ] Read `docs/stages/STAGE_10_REPORT.md` in full, including the Project-Wide Integrity Summary.
- [ ] Re-run `PYTHONPATH=src python -m pytest -q` in a clean environment (not the agent's ambient Python) and confirm the reported pass count independently.
- [ ] Spot-check at least one "fixed" finding per stage against the actual diff (`git diff` against commit `ba27461`), not just the stage report's prose description.
- [ ] Confirm no real dataset, pretrained weight, or credential has entered the working tree (`git status`, `find . -iname "*.pt" -o -iname "*.ckpt"`, as every stage report already does — repeat it yourself).
- [ ] Decide, as a human, whether any `SYNTHETIC_VALIDATED` component is ready for the next real-data step, and record that decision (not an AI-generated approval) in `docs/DECISIONS.md`.
- [ ] If this project is used in a thesis or manuscript, name the specific human author(s) responsible for each scientific claim, separately from this disclosure of AI-authored *code*.

## Disclaimer

Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
