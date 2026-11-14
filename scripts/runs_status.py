"""Print a compact status line per Layer 05/06 run directory (val metrics only).

    python scripts/runs_status.py /content/drive/MyDrive/MEM/runs/layer05 [log ...]
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    man_p = d / "run_manifest.json"
    if not man_p.exists():
        continue
    m = json.loads(man_p.read_text())
    tr = m.get("training", {})
    line = [d.name, m.get("status"), f"best_ep={tr.get('best_epoch')}/{tr.get('epochs_completed')}",
            f"early={tr.get('early_stopped')}"]
    vm = d / "val_metrics.json"
    if vm.exists():
        v = json.loads(vm.read_text())
        line += [f"acc={v['accuracy']:.4f}", f"bacc={v['balanced_accuracy']:.4f}", f"mf1={v['macro_f1']:.4f}",
                 f"n={v['n']}"]
        if "per_class" in v:
            weak = sorted(v["per_class"].items(), key=lambda kv: kv[1]["recall"])[:5]
            line.append("weakest=" + "; ".join(f"{k} R={c['recall']:.3f} n={c['support']}" for k, c in weak))
    elif "history" in m:
        line.append(f"epochs_logged={len(m['history'])}")
    for f in sorted(d.glob("outputs_*.json")):
        o = json.loads(f.read_text())
        line.append(f"{f.stem}: n={o['n']} check={o.get('reproduction_check')}")
    print(" | ".join(str(x) for x in line))
for log in sys.argv[2:]:
    p = Path(log)
    if p.exists():
        print(f"--- tail {log}\n" + p.read_text()[-800:])
