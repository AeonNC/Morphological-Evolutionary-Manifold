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


def policy_from_json(path: str, always_review: list) -> ReviewPolicy:
    d = json.loads(Path(path).read_text())
    return ReviewPolicy(min_top1_prob=d["chosen"]["min_top1_prob"], min_margin=d["chosen"]["min_margin"],
                        min_det_conf=d.get("min_det_conf", 0.5), always_review_labels=frozenset(always_review),
                        source=f"{path} (chosen on val calib_fit half; run {d['run_id']})")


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
        pol = policy_from_json(cfg["review_policy_json"], cfg.get("always_review_labels", []))
        return SmearReviewPipeline(Path(cfg["detector_weights"]), Path(cfg["classifier_run_dir"]),
                                   Path(cfg["calibration_json"]), pol, device=cfg.get("device"))

    pipe = get_pipeline()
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

    up = st.file_uploader("Blood-smear field image (no patient identifiers in file name or image)",
                          type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if not up:
        st.info("Upload one field image to start.")
        return
    raw = up.getvalue()
    report, calls = pipe.analyse(raw)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    st.subheader(f"{len(calls)} WBCs detected · {report['differential_provisional']['n_needs_review']} need your review")
    c1, c2 = st.columns([3, 2])
    c1.image(annotate(img, calls), caption="green = confident suggestion, amber = needs review", use_container_width=True)

    if "decisions" not in st.session_state or st.session_state.get("img") != report["image_sha256"]:
        st.session_state.img = report["image_sha256"]
        st.session_state.decisions = {c.cell_index: (None if c.needs_review else c.label) for c in calls}
    dec = st.session_state.decisions

    st.markdown("### Review queue (lowest confidence first)")
    for idx in report["review_queue_order"]:
        c = calls[idx]
        l, t, r, b = square_crop_box(c.bbox_xyxy, img.width, img.height)
        a, bcol, ccol = st.columns([1, 2, 2])
        a.image(img.crop((l, t, r, b)), width=160, caption=f"cell {idx}")
        bcol.markdown(f"**Suggestion: {c.label}** ({c.prob:.0%})  \n"
                      + "  \n".join(f"alt: {n} ({q:.0%})" for n, q in c.top3[1:]))
        bcol.markdown("**Why review:**  \n" + "  \n".join(f"- {r_}" for r_ in c.review))
        opts = ["— choose —"] + pipe.names + ["not a WBC / artefact", "cannot classify"]
        cur = dec.get(idx)
        choice = ccol.selectbox("Your call", opts, index=opts.index(cur) if cur in opts else 0, key=f"sel{idx}")
        dec[idx] = None if choice == "— choose —" else choice

    with st.expander("Confident suggestions (accept or change)"):
        for c in calls:
            if c.needs_review:
                continue
            opts = pipe.names + ["not a WBC / artefact", "cannot classify"]
            dec[c.cell_index] = st.selectbox(f"cell {c.cell_index}: suggested {c.label} ({c.prob:.0%})", opts,
                                             index=opts.index(dec[c.cell_index]) if dec[c.cell_index] in opts else 0,
                                             key=f"ok{c.cell_index}")

    pending = [i for i, v in dec.items() if v is None]
    c2.markdown("### Provisional differential")
    c2.dataframe(differential(calls)["by_label"], use_container_width=True)
    if pending:
        c2.warning(f"{len(pending)} cell(s) still need your decision before export.")
        return
    final = {}
    for v in dec.values():
        final[v] = final.get(v, 0) + 1
    c2.markdown("### Reviewer-confirmed differential")
    c2.dataframe([{"label": k, "count": n} for k, n in sorted(final.items(), key=lambda kv: -kv[1])],
                 use_container_width=True)
    export = {**report, "reviewer_decisions": {str(k): v for k, v in dec.items()},
              "reviewer_changed": [c.cell_index for c in calls if dec[c.cell_index] != c.label],
              "exported_at": datetime.now(timezone.utc).isoformat()}
    c2.download_button("Download review record (JSON)", json.dumps(export, indent=1),
                       file_name=f"review_{report['image_sha256'][:12]}.json", mime="application/json")


if __name__ == "__main__":
    main()
