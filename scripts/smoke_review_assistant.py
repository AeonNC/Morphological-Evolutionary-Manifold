"""End-to-end wiring check for the review assistant on a few images (no UI).

Usage: python scripts/smoke_review_assistant.py --config configs/app/review_assistant.yaml IMG [IMG ...]
Only use train/val images (never the locked test partition). Prints one line per image and
writes the full reports next to --out. This checks that the parts connect; it is not an
accuracy evaluation.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image  # noqa: E402

from mem.app.explain import explain_call, render_html_report, summarize_image  # noqa: E402
from mem.app.case_analysis import build_case_analysis, embedding_map_png  # noqa: E402
from mem.app.review_app import annotate, build_pipeline, load_case_resources, load_config, load_track_record, png_bytes  # noqa: E402
from mem.app.review_assistant import square_crop_box  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", default="/content/review_smoke")
ap.add_argument("images", nargs="*")
ap.add_argument("--val-sample", type=int, default=0, help="add N val images, one per class (never test)")
a = ap.parse_args()
cfg = load_config(a.config)
if a.val_sample:
    from mem.detection.membership_lock import MembershipLock
    lock = MembershipLock.load(Path(cfg["lock_path"]))
    lock.verify(require_approval=True)
    seen = {}
    for rid in lock.ids("val"):
        m = lock.members[rid]
        if m["label"] not in seen:
            seen[m["label"]] = str(Path(cfg["data_root"]) / m["member"].split("::", 1)[-1])
    a.images += [seen[k] for k in sorted(seen)][:a.val_sample]
    print("val sample:", [Path(x).parent.name + "/" + Path(x).name for x in a.images])
pipe = build_pipeline(cfg)
track = load_track_record(cfg, pipe)
knn_ref, kg = load_case_resources(cfg, pipe)
print('rare-cell reference:', 'loaded' if knn_ref else 'NOT CONFIGURED', '| knowledge graph:', 'loaded' if kg else 'missing')
print('track record:', 'loaded' if track else 'NOT CONFIGURED')
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for p in a.images:
    rep, calls = pipe.analyse(Path(p).read_bytes())
    expl = [explain_call(c, track) for c in calls]
    summary = summarize_image(calls)
    img = Image.open(p).convert("RGB")
    crops = [img.crop(square_crop_box(c.bbox_xyxy, img.width, img.height, pipe.crop_margin)) for c in calls]
    case = build_case_analysis(calls, pipe.last_embeddings, knn_ref, kg)
    mp = (embedding_map_png(pipe.reference.e, pipe.reference.labels, pipe.names, pipe.last_embeddings,
                            [c.cell_index for c in calls]) if pipe.reference is not None and calls else None)
    (out / f"{Path(p).stem}.json").write_text(json.dumps({**rep, "explanations": expl, "image_summary": summary,
                                                         "case_analysis": case}, indent=1))
    (out / f"{Path(p).stem}.html").write_text(render_html_report(
        rep, expl, summary=summary, annotated_png=png_bytes(annotate(img, calls)), crops_png=[png_bytes(c) for c in crops],
        case=case, embedding_map_png=mp))
    print("   SCREENING:", case["findings"]["statement"])
    print("   RARE-CELL:", [(r["cell_index"], r["atypicality_percentile"]) for r in case["rare_cell"]],
          "| BIOLOGY:", [b["label"] for b in case["biology_context"]])
    for x in expl[:2]:
        print("   ", x["plain_language"])
    print(Path(p).name, "| cells", len(calls), "|",
          [(c.label, round(c.prob, 2), "REVIEW" if c.needs_review else "ok",
           [n[1] for n in c.neighbours]) for c in calls][:5])
