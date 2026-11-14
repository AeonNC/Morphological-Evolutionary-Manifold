# Incident and Recovery Procedure

> **Research Use Only.** MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.

This document exists because a real incident already happened during this project's own development (Stage 4) and was caught, not because one is hypothetical.

## Incident log

### 2026-11-11 — Unauthorized real-weight download during Stage 4 testing

**What happened:** Installing `ultralytics` (a declared, legitimate dependency) to exercise the real detector backend caused two pre-existing tests to construct a real `YOLO()` object with no backend override, which triggered Ultralytics' own first-use behavior of downloading `yolo11n.pt` from the internet into the repository root.

**How it was caught:** A `find . -iname "*.pt"` filesystem scan, run as a routine check after installing a new dependency (now standard practice after every stage, see every `STAGE_N_REPORT.md`'s "Commands actually executed" section).

**Immediate response:** The downloaded file was deleted immediately. `git status`/`git ls-files` were used to confirm it had never been staged or committed.

**Root-cause fix:** `MEMDetector` (`src/mem/detection/yolo.py`) was rewritten as a lazy shim that never constructs a real backend at test/import time; the two affected tests were rewritten to use `MockDetector` or to monkeypatch the real backend rather than relying on a dependency being *absent* to stay safe. See `docs/stages/STAGE_4_REPORT.md` and `KNOWN_ISSUES.md` #28-29.

**Lesson applied project-wide:** every subsequent stage, before installing any new dependency, was instructed to assume a similar incident is possible and to scan for unexpected new files immediately after.

## General recovery procedure for a future incident

If you discover a real dataset, model weight, credential, or other prohibited artifact has entered this working tree:

1. **Do not commit or push.** If it has already been committed, do not force-push over it blindly — `git log` to find exactly which commit introduced it first (a `git filter-repo`/history-rewrite is a separate, deliberate, human-approved operation, not a reflex).
2. **Delete the artifact from the working tree.** `git status --short` and `git ls-files` to confirm it was never tracked, or confirm the full set of commits that need history surgery.
3. **Identify the root cause**, not just the symptom: which code path constructed/downloaded/wrote the artifact, and why it happened without an explicit, logged authorization step. Reproduce it once, deliberately, to confirm the fix actually closes the path (see Stage 4's example above).
4. **Fix the code path**, not just the test that exposed it — a fix that only changes the one test that happened to trigger the incident will not prevent the same root cause from firing through a different caller.
5. **Record the incident in this file** (prepend a dated entry, same format as above) and in `docs/KNOWN_ISSUES.md`/`docs/DECISIONS.md`, with the exact commands used to detect and verify the fix.
6. **Re-run the full test suite and a fresh file-system scan** (`find . -iname "*.pt" -o -iname "*.pth" -o -iname "*.ckpt" -o -iname "*.npy"`, outside `.git`) before continuing any further stage's work.

## Related, already-built mechanisms (reuse, don't re-invent)

- **Checkpoint-integrity / weights-provenance policy** — `mem.detection.weights_provenance` (Stage 4), `mem.governance` checkpoint-origin checks (Stage 1): verify hash/source before loading any checkpoint, rather than discovering a bad one after the fact.
- **Secret redaction in logs** — `mem.governance` logging utilities (Stage 1): applied project-wide so an incident investigation does not itself leak a secret into a report.
- **PHI/identifier-pattern scanning** — `mem.data.privacy.scanner` (Stage 1/10): flags candidate filenames for review; it does **not** prove de-identification (documented limitation — see `docs/KNOWN_ISSUES.md`), so a human must still review flagged items, and absence of a flag is not proof of safety either (see the known gap in its filename-pattern coverage, `docs/KNOWN_ISSUES.md`).
- **Quarantine, not auto-delete** — any record flagged as suspicious by the privacy scanner is meant to go into an exclusion/quarantine index for human review, never silently deleted or altered (contract requirement, Stage 1/2).

## Disclaimer

Research Use Only. MEM is not validated for clinical diagnosis, treatment selection, molecular profiling, clonal lineage reconstruction, or clinical minimal/measurable residual disease reporting.
