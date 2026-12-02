"""Streamlit UI for the smear review assistant (Research Use Only).

Run:
    streamlit run src/mem/app/review_app.py -- --config configs/app/review_assistant.yaml

The reviewer sees, for every detected WBC: the suggested label, its calibrated probability,
the two runner-up classes, and the plain-language reasons the cell was (or was not) sent to
review. The reviewer accepts or changes every label in the queue; the export keeps the
assistant's suggestion and the reviewer's decision side by side, so the reviewer stays the
decision maker and disagreements can be audited later.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mem.app.case_analysis import build_case_analysis, embedding_map_png, load_kg  # noqa: E402
from mem.app.run_artifacts import build_bundle, zip_bundle  # noqa: E402
from mem.app.explain import (  # noqa: E402
    CHECKLIST_STATUS,
    MORPHOLOGY_CHECKLIST,
    TEST_SUMMARY,
    TrackRecord,
    explain_call,
    render_html_report,
    summarize_image,
)
from mem.app.review_assistant import (  # noqa: E402
    DISCLAIMER,
    ReviewPolicy,
    SmearReviewPipeline,
    differential,
    square_crop_box,
)


def _args():  # noqa: D103
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])


def load_config(path: str) -> dict:
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    for k in ("detector_weights", "classifier_run_dir", "calibration_json", "review_policy_json"):
        if not cfg.get(k):
            raise SystemExit(f"config missing {k}")
    return cfg


def policy_from_json(path: str, always_review: list, min_neighbour_agreement: float = 0.0,
                     min_det_conf: float = 0.5, min_reference_similarity: float = 0.0) -> ReviewPolicy:
    d = json.loads(Path(path).read_text())
    return ReviewPolicy(min_top1_prob=d["chosen"]["min_top1_prob"], min_margin=d["chosen"]["min_margin"],
                        min_det_conf=min_det_conf, always_review_labels=frozenset(always_review),
                        min_neighbour_agreement=min_neighbour_agreement,
                        min_reference_similarity=min_reference_similarity,
                        source=f"{path} (chosen on val calib_fit half; run {d['run_id']})")


def build_pipeline(cfg: dict) -> SmearReviewPipeline:
    pol = policy_from_json(cfg["review_policy_json"], cfg.get("always_review_labels", []),
                           float(cfg.get("min_neighbour_agreement", 0.0)), float(cfg.get("min_det_conf", 0.5)),
                           float(cfg.get("min_reference_similarity", 0.0)))
    ref = cfg.get("reference_outputs")
    return SmearReviewPipeline(Path(cfg["detector_weights"]), Path(cfg["classifier_run_dir"]),
                               Path(cfg["calibration_json"]), pol, device=cfg.get("device"),
                               crop_margin=float(cfg.get("crop_margin", 0.15)),
                               reference_outputs=Path(ref) if ref else None)


def reference_paths(cfg: dict) -> dict:
    """record id -> image path for training reference cells (thumbnails only)."""
    if not (cfg.get("lock_path") and cfg.get("data_root")):
        return {}
    from mem.data.locked_image_dataset import LockedImageDataset
    from mem.detection.membership_lock import MembershipLock
    lock = MembershipLock.load(Path(cfg["lock_path"]))
    names = sorted({m["label"] for m in lock.members.values()})
    ds = LockedImageDataset(lock, "train", Path(cfg["data_root"]), {n: i for i, n in enumerate(names)})
    return {str(i): p for i, p in zip(ds.ids, ds.paths)}


def load_track_record(cfg: dict, pipe: SmearReviewPipeline):
    """Validation track record for the classifier in use; refuses one built from another checkpoint."""
    p = cfg.get("track_record_json")
    if not p:
        return None
    return TrackRecord.load(Path(p), expect_checkpoint_sha256=pipe.provenance["classifier_checkpoint_sha256"])


def load_case_resources(cfg: dict, pipe: SmearReviewPipeline):
    """Val kNN-5 reference (hash-checked) and the Layer 10 knowledge graph, if configured."""
    ref = None
    p = cfg.get("rare_cell_reference_json")
    if p:
        d = json.loads(Path(p).read_text())
        if d["checkpoint_sha256"] != pipe.provenance["classifier_checkpoint_sha256"]:
            raise SystemExit("rare-cell reference was built from a different checkpoint than the one in use")
        ref = d["val_knn5_similarity"]
    root = Path(__file__).resolve().parents[3]
    n, e = Path(cfg.get("kg_nodes_csv", root / "configs/knowledge_graph/nodes.csv")), \
        Path(cfg.get("kg_edges_csv", root / "configs/knowledge_graph/edges.csv"))
    kg = load_kg(n, e) if n.exists() and e.exists() else None
    return ref, kg


def png_bytes(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def annotate(img, calls):
    from PIL import ImageDraw
    out = img.copy()
    d = ImageDraw.Draw(out)
    for c in calls:
        col = (230, 150, 0) if c.needs_review else (0, 160, 80)
        d.rectangle(c.bbox_xyxy, outline=col, width=3)
        d.text((c.bbox_xyxy[0] + 3, c.bbox_xyxy[1] + 2), str(c.cell_index), fill=col)
    return out


def main():
    import streamlit as st
    from PIL import Image

    st.set_page_config(page_title="MEM smear review assistant (RUO)", layout="wide")
    st.error(f"**{DISCLAIMER}**")
    cfg = load_config(_args().config)

    @st.cache_resource
    def get_pipeline():
        return build_pipeline(cfg)

    @st.cache_resource
    def ref_paths():
        return reference_paths(cfg)

    pipe = get_pipeline()

    @st.cache_resource
    def get_track():
        return load_track_record(cfg, pipe)

    track = get_track()

    @st.cache_resource
    def get_case_resources():
        return load_case_resources(cfg, pipe)

    knn_ref, kg = get_case_resources()
    with st.sidebar:
        st.header("Models in use")
        st.json(pipe.provenance, expanded=False)
        st.header("Review rule")
        p = pipe.policy
        st.markdown(f"- top-class probability < **{p.min_top1_prob}** → review\n"
                    f"- gap to runner-up < **{p.min_margin}** → review\n"
                    f"- detector confidence < **{p.min_det_conf}** → review\n"
                    f"- always reviewed: {', '.join(sorted(p.always_review_labels)) or 'none'}")
        st.caption(p.source)
        st.header("How this model performed")
        st.markdown("\n".join(f"- {k.replace('_', ' ')}: **{v}**" for k, v in TEST_SUMMARY.items()))
        st.caption("Locked internal test, evaluated once. Track records shown per cell come from validation cells."
                   if track else "No track record configured: per-cell validation evidence is unavailable.")

    up = st.file_uploader("Blood-smear field image (no patient identifiers in file name or image)",
                          type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if not up:
        st.info("Upload one field image to start.")
        return
    raw = up.getvalue()
    report, calls = pipe.analyse(raw)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    expl = [explain_call(c, track) for c in calls]
    summary = summarize_image(calls)
    margin = pipe.crop_margin  # show the reviewer exactly the crop the model classified
    crops = [img.crop(square_crop_box(c.bbox_xyxy, img.width, img.height, margin)) for c in calls]
    st.subheader(f"{len(calls)} WBCs detected · {report['differential_provisional']['n_needs_review']} need your review")
    st.info(summary)
    embs = getattr(pipe, "last_embeddings", None)
    case = build_case_analysis(calls, embs, knn_ref, kg)
    f = case["findings"]
    box = {"candidate_abnormal_cells": st.error, "none_seen": st.success}.get(f["flag"], st.warning)
    box(f"**Screening:** {f['statement']}")
    st.caption(f"{f['status']} {f['label_note']} {f['blast_note']}")
    if f["findings"]:
        st.dataframe([{"finding": r["description"], "cells": r["n_cells"], "percent": r["percent"],
                       "95 % CI": f"{r['ci95_percent'][0]}–{r['ci95_percent'][1]} %",
                       "category": "candidate abnormal" if r["suspicious"] else "supportive finding",
                       "cell #": ", ".join(map(str, r["cell_indices"]))} for r in f["findings"]],
                     use_container_width=True, hide_index=True)
    map_png = None
    if pipe.reference is not None and embs is not None and len(calls):
        map_png = embedding_map_png(pipe.reference.e, pipe.reference.labels, pipe.names, embs,
                                    [c.cell_index for c in calls])
    t1, t2, t3, t4 = st.tabs(["Population morphology / MTDI (Branch A)", "Rare-cell screening (Branch C)",
                              "Biology context (Branch B)", "Embedding map"])
    d = case["diversity"]
    t1.markdown(f"**{d['n_cell_types']} suggested cell types** among {d['n_cells']} cells · Shannon entropy "
                f"**{d['shannon_entropy']}** (max {d['max_entropy_for_types']} for this many types)")
    t1.markdown(f"Embedding dispersion: **{d.get('embedding_dispersion', 'n/a')}** ({d.get('dispersion_note', 'needs ≥ 2 cells')})")
    t1.caption(f"{d['measure_name']} {d['method']}. {d['topology_note']} {d.get('caution', '')}")
    if d.get("topology"):
        t1.json(d["topology"])
    t2.caption("Atypicality = share of validation cells that look more typical than this cell (kNN-5 similarity "
               "to training cells; Layer 09's best detector). High = unusual-looking, worth a closer look; not a diagnosis.")
    rs = case["rare_cell_summary"]
    if rs.get("threshold_knn5_similarity") is not None:
        t2.markdown(f"**{rs['n_flagged']} of {rs['n_scored']} cells flagged as candidate rare / morphologically unusual** "
                    f"(kNN-5 similarity < {rs['threshold_knn5_similarity']}). {rs['threshold_provenance']}.")
        gal = [cid for cid in rs["ranked_most_unusual"]][:6]
        if gal:
            t2.caption("Most unusual cells first (the model's crops):")
            t2.image([crops[i] for i in gal], width=96, caption=[f"cell {i}" for i in gal])
    t2.dataframe(case["rare_cell"], use_container_width=True, hide_index=True)
    if case["biology_context"]:
        for b in case["biology_context"]:
            t3.markdown(f"**{b['label']}** → " + " → ".join(f"{h['to']} *({h['association_type']}, {h['review_status']})*"
                                                         for h in b["path"]))
        t3.caption(case["biology_context"][0]["disclaimer"])
    else:
        t3.info("No suggested cell type has curated literature context in the Layer 10 knowledge graph.")
    if map_png:
        t4.image(map_png, use_container_width=True)
    else:
        t4.info("Embedding map unavailable (no reference cells configured).")
    c1, c2 = st.columns([3, 2])
    c1.image(annotate(img, calls), caption="green = confident suggestion, amber = needs review", use_container_width=True)

    if "decisions" not in st.session_state or st.session_state.get("img") != report["image_sha256"]:
        st.session_state.img = report["image_sha256"]
        st.session_state.decisions = {c.cell_index: (None if c.needs_review else c.label) for c in calls}
    dec = st.session_state.decisions

    st.markdown("### Review queue (lowest confidence first)")
    for idx in report["review_queue_order"]:
        c = calls[idx]
        x = expl[idx]
        a, bcol, ccol = st.columns([1, 2, 2])
        a.image(crops[idx], width=160, caption=f"cell {idx} (model's crop)")
        bcol.markdown(f"**Suggestion: {c.label}** ({c.prob:.0%})  \n"
                      + "  \n".join(f"alt: {n} ({q:.0%})" for n, q in c.top3[1:]))
        bcol.markdown(x["plain_language"])
        with bcol.expander("What to check under the microscope"):
            st.markdown(f"**If {c.label}:**\n" + "\n".join(f"- {f}" for f in x["check_for_suggestion"]))
            alt = x["check_for_main_alternative"]
            if alt and alt["features"]:
                st.markdown(f"**If {alt['label']} (main alternative):**\n" + "\n".join(f"- {f}" for f in alt["features"]))
            st.caption(CHECKLIST_STATUS)
        if "track_record" in x:
            with bcol.expander(f"Track record of '{c.label}' suggestions on validation"):
                tr = track.by_pred[c.label]
                st.dataframe([{"confidence": b["band"], "cells": b["n"],
                               "correct": ("n/a" if b["accuracy"] is None else f"{b['accuracy']:.0%}")}
                              for b in tr["by_confidence"]], use_container_width=True, hide_index=True)
                if tr["when_wrong_actually"]:
                    st.caption("When wrong, actually: " + ", ".join(f"{w['label']} ({w['n']})" for w in tr["when_wrong_actually"]))
        if c.neighbours:
            paths = ref_paths()
            bcol.caption("Most similar reference (training) cells: "
                         + ", ".join(f"{lab} ({sim:.2f})" for _, lab, sim in c.neighbours))
            thumbs = [Image.open(paths[rid]) for rid, _, _ in c.neighbours if rid in paths]
            if thumbs:
                bcol.image(thumbs, width=64, caption=[lab for rid, lab, _ in c.neighbours if rid in paths])
        opts = ["— choose —"] + pipe.names + ["not a WBC / artefact", "cannot classify"]
        cur = dec.get(idx)
        choice = ccol.selectbox("Your call", opts, index=opts.index(cur) if cur in opts else 0, key=f"sel{idx}")
        dec[idx] = None if choice == "— choose —" else choice

    with st.expander("Confident suggestions (accept or change)"):
        for c in calls:
            if c.needs_review:
                continue
            opts = pipe.names + ["not a WBC / artefact", "cannot classify"]
            k1, k2 = st.columns([1, 4])
            k1.image(crops[c.cell_index], width=96)
            dec[c.cell_index] = k2.selectbox(f"cell {c.cell_index}: suggested {c.label} ({c.prob:.0%})", opts,
                                             index=opts.index(dec[c.cell_index]) if dec[c.cell_index] in opts else 0,
                                             key=f"ok{c.cell_index}")
            k2.caption(expl[c.cell_index]["plain_language"])

    pending = [i for i, v in dec.items() if v is None]
    c2.markdown("### Provisional differential")
    c2.dataframe(differential(calls)["by_label"], use_container_width=True)
    run_cfg = {"app_config": cfg, "review_policy": report["review_policy"], "crop_margin": pipe.crop_margin}
    if pending:
        c2.warning(f"{len(pending)} cell(s) still need your decision before export.")
        c2.download_button("Download run bundle without review (ZIP: config, environment, outputs, embeddings, "
                           "inventory)", zip_bundle(build_bundle(report=report, case=case, embeddings=embs,
                                                                 config=run_cfg, explanations=expl)),
                           file_name=f"run_{report['image_sha256'][:12]}_unreviewed.zip", mime="application/zip")
        return
    final = {}
    for v in dec.values():
        final[v] = final.get(v, 0) + 1
    c2.markdown("### Reviewer-confirmed differential")
    c2.dataframe([{"label": k, "count": n} for k, n in sorted(final.items(), key=lambda kv: -kv[1])],
                 use_container_width=True)
    export = {**report, "explanations": expl, "image_summary": summary, "case_analysis": case,
              "reviewer_decisions": {str(k): v for k, v in dec.items()},
              "reviewer_changed": [c.cell_index for c in calls if dec[c.cell_index] != c.label],
              "exported_at": datetime.now(timezone.utc).isoformat()}
    c2.download_button("Download review record (JSON)", json.dumps(export, indent=1),
                       file_name=f"review_{report['image_sha256'][:12]}.json", mime="application/json")
    html_doc = render_html_report(report, expl, summary=summary, annotated_png=png_bytes(annotate(img, calls)),
                                  crops_png=[png_bytes(c) for c in crops],
                                  reviewer_decisions={str(k): v for k, v in dec.items()},
                                  case=case, embedding_map_png=map_png)
    c2.download_button("Download printable report (HTML)", html_doc,
                       file_name=f"review_{report['image_sha256'][:12]}.html", mime="text/html")
    reviewer = {"decisions": export["reviewer_decisions"], "changed": export["reviewer_changed"],
                "exported_at": export["exported_at"]}
    c2.download_button("Download run bundle (ZIP, with integrity inventory)",
                       zip_bundle(build_bundle(report=report, case=case, embeddings=embs, config=run_cfg,
                                               explanations=expl, reviewer=reviewer)),
                       file_name=f"run_{report['image_sha256'][:12]}.zip", mime="application/zip")


if __name__ == "__main__":
    main()
