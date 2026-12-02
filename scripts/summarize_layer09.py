"""Print a compact table from rare_cell_benchmark.json."""
import json
import sys

d = json.load(open(sys.argv[1]))
for feat, r in d["results"].items():
    print(f"## {feat}: {r['features']} | PCA-50 EVR {r['pca_explained_variance']:.3f} | train ref {r['n_train_reference']}")
    for tgt, t in r["targets"].items():
        print(f"# {tgt}: n_target_val={t['n_target_val']} halves {t['n_threshold_half']}/{t['n_assessment_half']}")
        for dn, x in t["detectors"].items():
            c = x["assessment_cell_metrics"]
            ops = []
            for k, o in x["operating_points"].items():
                a, s = o["assessment_half"], o["screening_model"]
                ops.append(f"{k}: TPR {a['tpr']:.3f} FPR {a['fpr']:.4f} m={o['bag_rule_min_flagged']} "
                           f"resolvable={o['selected_on_threshold_half']['fpr_resolvable']} "
                           "Palert " + " ".join(f"{p}:{v['p_alert']:.3f}" for p, v in s.items()))
            print(f"  {dn:18s} AUROC {c['auroc']:.4f} AUPRC {c['auprc']:.4f} (chance {c['auprc_chance']:.3f}) | "
                  + " | ".join(ops))
