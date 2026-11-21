#!/usr/bin/env python
"""Render docs/evidence/conf_e2e3_results.md from runs/conf_e2e3/conf_e2e3_audit.json. Research Use Only."""
import json
import sys
from pathlib import Path

res = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
L = ["# Conference audit E2/E3 — results (13A cohort, MLL-Helmholtz / AML_Hehr)", "",
     "Research Use Only. Pre-registered: docs/DECISIONS.md 2026-11-21 06:50 UTC. Script `scripts/conf_e2e3_audit.py`.", "",
     f"Patients {res['n_patients']} (AML {res['n_aml']}, control {res['n_control']}); images {res['n_images']}; "
     f"overlap-excluded {res['n_overlap_excluded']}; undecodable {res['n_undecodable']}. Created {res['created_at']}.", "",
     "Patient-level CV AUROC (logistic regression, stratified 5-fold, seeds 0-4; 95 % CI = patient bootstrap, seed 0).", "",
     "| Condition | Feature group | AUROC mean ± SD | 95 % CI | Images used | Pre-registered reading |",
     "|---|---|---|---|---|---|"]
for c, groups in res["results"].items():
    for g, r in groups.items():
        if "mean" not in r:
            L.append(f"| {c} | {g} | — | — | — | {r.get('error')} |"); continue
        lo, hi = r["ci95_patient_bootstrap_seed0"]
        L.append(f"| {c} | {g} | {r['mean']:.3f} ± {r['sd']:.3f} | {lo:.3f}–{hi:.3f} | {r['images_used']} | {r['reading']} |")
L += ["", "Per-condition counts (images where normalisation fell back to the raw image / where the cell mask failed):", ""]
for c, k in res["per_condition_counts"].items():
    L.append(f"- {c}: normalisation fallback {k['norm_fallback']}, mask failed {k['mask_failed']}")
L += ["", f"Stain reference: {res['stain_reference']}. No reference fitted on this cohort.", ""]
out.write_text("\n".join(L) + "\n")
print("\n".join(L))
