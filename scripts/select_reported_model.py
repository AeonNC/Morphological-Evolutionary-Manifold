"""Apply the pre-registered val-only selection rule (docs/DECISIONS.md, 2026-11-14) and record it.

Reads only val_metrics.json files. Never reads test outputs; refuses to run if any
ladder run already has test_evaluated=True (selection must precede test access).
"""
import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

CONFIGS = {"resnet50": "mll23_resnet50_s{}", "efficientnet_b0": "mll23_efficientnet_b0_s{}",
           "vit_small": "mll23_vit_small_s{}", "vit_small_gla": "mll23_vit_small_gla_s{}",
           "vit_small_gla_supcon": "mll23_vit_small_gla_supcon_s{}"}
SIMPLICITY = ["resnet50", "efficientnet_b0", "vit_small", "vit_small_gla", "vit_small_gla_supcon"]

ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = Path(a.runs_root)
table = {}
for cfg, pat in CONFIGS.items():
    vals = []
    for s in (42, 43, 44):
        d = root / pat.format(s)
        if (d / "val_metrics.json").exists():
            man = json.loads((d / "run_manifest.json").read_text())
            if man.get("test_evaluated"):
                raise SystemExit(f"{d.name} already test-evaluated: selection must precede test access")
            vals.append(json.loads((d / "val_metrics.json").read_text())["balanced_accuracy"])
    if vals:
        table[cfg] = {"seeds": len(vals), "val_bal_acc": vals, "mean": statistics.mean(vals)}
best = max(table.values(), key=lambda v: v["mean"])["mean"]
tied = [c for c in SIMPLICITY if c in table and best - table[c]["mean"] <= 0.005]
chosen = tied[0]
out = {"rule": "highest mean val balanced accuracy over available seeds; ties within 0.005 -> simpler",
       "table": table, "chosen": chosen, "tied_within_0.005": tied,
       "decided_at": datetime.now(timezone.utc).isoformat(), "uses_test_data": False}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
