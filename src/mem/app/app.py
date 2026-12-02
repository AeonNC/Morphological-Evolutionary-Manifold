"""MEM research-only Streamlit demo application (Stage 10).

Every result shown on every page is either (a) computed for real, in-process,
from the project's own Stage 1-9 modules, on data the user explicitly
generates or uploads in this session, or (b) a capability that is disabled
and labeled as such because no validated model/checkpoint/real dataset is
available in this repository (none is downloaded here; see the project
contract). Nothing in this file prints a hardcoded number, a fabricated
prediction, or a disease/diagnosis label. If a prior version of this file
did so, that was a defect (see docs/stages/STAGE_10_REPORT.md), not a
feature this version preserves.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import mem
from mem.data.privacy.scanner import scan_text_for_phi
from mem.detection.backend import DetectorConfig, MockDetector
from mem.knowledge_graph.fixtures import build_fictional_fixture_graph
from mem.preprocessing.image_validation import SafeImageDecoder
from mem.preprocessing.pipeline import PreprocessingPipeline
from mem.reporting.experiment_registry import build_core_comparison_registry
from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import (
    compute_knn_graph_modularity,
    compute_morphological_diversity_index,
    compute_persistence_entropy,
    compute_total_persistence,
)
from mem.anomaly.models import AnomalyDetector, AnomalyDetectorNotFittedError

st.set_page_config(page_title="MEM Research Demo", layout="wide")

APP_VERSION = mem.__version__
GIT_COMMIT = "ba27461 (+ uncommitted Stage 0-10 research changes; see docs/HANDOFF.md)"


# ---------------------------------------------------------------------------
# Persistent safety banner + scope footer (contract SAFETY section)
# ---------------------------------------------------------------------------
def render_disclaimer() -> None:
    st.warning(f"**RESEARCH USE ONLY.** {mem.DISCLAIMER}")


def render_scope_footer() -> None:
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"MEM v{APP_VERSION}  \n"
        f"Commit: {GIT_COMMIT}  \n"
        "Data source: synthetic fixtures / your own uploaded research images only. "
        "No real patient data ships with or is fetched by this app.  \n"
        "Clinical validation: **NOT ESTABLISHED.**  \n"
        "Every number on this page is computed in-process from the inputs shown; "
        "none is a stored or hardcoded result."
    )


def disabled_feature(name: str, reason: str) -> None:
    """Render a capability as explicitly disabled, never faked."""
    st.info(f"**{name}: NOT IMPLEMENTED in this research demo.**\n\n{reason}")


# ---------------------------------------------------------------------------
# Safe upload handling (contract: SafeImageDecoder, size limits, no
# persistence by default, PHI-pattern filename scan)
# ---------------------------------------------------------------------------
def safe_process_upload(uploaded_file) -> Optional[Path]:
    """Validate an uploaded research image and return a path to a decoded,
    non-persistent temp copy, or None (with an on-screen error) if rejected.
    """
    filename = uploaded_file.name
    phi_findings = scan_text_for_phi(filename)
    if phi_findings:
        st.error(
            f"Upload rejected: possible identifying information detected in the "
            f"filename itself ({phi_findings}). Rename the file and remove any "
            f"name/ID/date pattern before re-uploading. This app does not accept "
            f"patient-identifiable uploads."
        )
        return None

    with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".png", delete=False) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = Path(tmp.name)

    decoder = SafeImageDecoder()
    _, validation = decoder.decode(tmp_path)
    if not validation.valid:
        st.error(
            "Upload rejected by SafeImageDecoder (this is the real failure path, "
            f"not a mocked error screen): {validation.errors}"
        )
        tmp_path.unlink(missing_ok=True)
        return None
    if validation.warnings:
        st.warning(f"Upload accepted with warnings: {validation.warnings}")
    return tmp_path


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home() -> None:
    st.subheader("Welcome to the MEM Research Framework")
    st.markdown(
        """
        MEM is a research pipeline for exploring morphology-based cell
        embeddings in blood-smear imagery. It does **not** diagnose disease,
        estimate minimal/measurable residual disease, or interpret genetic
        entities for any individual patient.

        **What this demo actually does, on data you provide or that is
        generated here, in this session:**
        - Real safe-image-decoding and real quality-control checks (Stage 3) on
          an image you upload.
        - A structural demonstration of the cell-detection interface using a
          mock backend (no real trained detector weights ship with this repo).
        - Real persistent-homology computation (Stage 6) and a real
          Morphological Diversity Index, run on synthetic demo embeddings you
          generate on this page — never on real patient data.
        - A real, genuinely-trained Deep SVDD anomaly detector (Stage 7), fit
          and scored in-session on the same synthetic embeddings.
        - A real evidence-backed knowledge graph (Stage 8) built entirely from
          **fictional** fixture data — no real gene, disease, or pathway names.
        - A real, pre-specified experiment registry (Stage 9) showing honest
          `NOT_STARTED`/`SYNTHETIC_VALIDATED` status, never a fabricated result.
        """
    )
    st.info(
        "Do not upload real patient images, identifiable data, or anything "
        "subject to clinical data-governance rules. This is a local research "
        "demo, not a clinical or production system."
    )


def page_morphology() -> None:
    st.subheader("Image Upload: Safe Decoding + Quality Control")
    st.caption(
        "Runs the real Stage 3 SafeImageDecoder and PreprocessingPipeline QC "
        "checks on an image you upload. Upload a non-identifying research "
        "image (a synthetic test patch, a public-domain photo, etc.) -- do "
        "not upload real patient material."
    )
    uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        tmp_path = safe_process_upload(uploaded_file)
        if tmp_path is not None:
            try:
                pipeline = PreprocessingPipeline(stain_mode="raw")
                array, metadata = pipeline.process(tmp_path)
                col1, col2 = st.columns(2)
                with col1:
                    st.image(Image.open(tmp_path), caption="Uploaded image (as decoded)", use_column_width=True)
                with col2:
                    st.write("### Real computed QC result")
                    if array is None:
                        st.error(f"Processing failed: {metadata}")
                    else:
                        qc = metadata["qc"]
                        st.metric("QC status", metadata["status"].upper())
                        st.write(f"Blur score: {qc.blur_score:.2f}")
                        st.write(f"Brightness score: {qc.brightness_score:.2f}")
                        st.write(f"Contrast score: {qc.contrast_score:.2f}")
                        st.write(f"Saturation score: {qc.saturation_score:.2f}")
                        st.write(f"Width x Height: {qc.width} x {qc.height}")
                        st.write(f"Flags: {list(qc.flags) or 'none'}")
                        st.caption(
                            "Stain mode is fixed to 'raw' in this demo: Macenko/Reinhard "
                            "normalization requires a train-split-validated reference "
                            "image (Stage 3 FitGuard), which this single-upload demo "
                            "page does not have."
                        )
            finally:
                tmp_path.unlink(missing_ok=True)

    st.markdown("---")
    disabled_feature(
        "Cell-type / blast classification",
        "No classifier model is trained, checkpointed, or validated against real "
        "labels anywhere in this repository (Stage 5 covers the representation "
        "architecture only, on synthetic fixtures). Displaying a predicted class "
        "or confidence here would be fabricated. This control is disabled.",
    )


def page_detection() -> None:
    st.subheader("Cell Detection Interface (structural demo only)")
    st.caption(
        "Demonstrates the real detection interface (mem.detection.backend) using "
        "an explicit mock backend. No real trained YOLO weights are downloaded "
        "or shipped with this repository (the project contract prohibits "
        "acquiring real model weights), so this page cannot and does not "
        "perform real cell localization."
    )
    uploaded_file = st.file_uploader("Upload an image for the detection demo", type=["jpg", "jpeg", "png"], key="det_upload")
    if uploaded_file:
        tmp_path = safe_process_upload(uploaded_file)
        if tmp_path is not None:
            try:
                detector = MockDetector(DetectorConfig())
                detections = detector.predict(tmp_path)
                st.image(Image.open(tmp_path), caption="Uploaded image", use_column_width=True)
                st.write(f"Mock backend returned **{len(detections)}** detection(s).")
                st.info(
                    "A real backend is available at "
                    "`mem.detection.backend.create_detector(backend='ultralytics')` "
                    "and is covered by Stage 4's tests, but requires a "
                    "verified, hash-checked weights file this demo does not provide."
                )
            finally:
                tmp_path.unlink(missing_ok=True)

    st.markdown("---")
    disabled_feature(
        "Patch extraction with full provenance",
        "Implemented and tested (Stage 4, mem.detection.patches) but requires "
        "detector output and a locked dataset manifest to run meaningfully; not "
        "wired into this single-image demo page.",
    )


def _generate_demo_embeddings(seed: int, n_per_cluster: int, dim: int) -> np.ndarray:
    """Fixed-seed SYNTHETIC embeddings for demo purposes only. These are not
    derived from any real cell image and do not represent any real patient
    or sample."""
    rng = np.random.default_rng(seed)
    cluster_a = rng.normal(loc=0.0, scale=0.5, size=(n_per_cluster, dim))
    cluster_b = rng.normal(loc=4.0, scale=0.5, size=(n_per_cluster, dim))
    return np.vstack([cluster_a, cluster_b])


def page_topology() -> None:
    st.subheader("Topological Morphology Analysis")
    st.caption(
        "Runs the real Stage 6 TopologyAnalyzer and Morphological Diversity "
        "Index on SYNTHETIC demo embeddings generated below with a fixed "
        "seed -- not real cell embeddings, not a real patient or sample."
    )
    seed = st.number_input("Random seed", min_value=0, value=0, step=1)
    n_per_cluster = st.slider("Points per synthetic cluster", 5, 60, 20)

    if st.button("Generate synthetic embeddings and compute real topology"):
        embeddings = _generate_demo_embeddings(seed=int(seed), n_per_cluster=int(n_per_cluster), dim=16)
        st.caption(f"Generated {embeddings.shape[0]} SYNTHETIC points, dim={embeddings.shape[1]}. Not real data.")

        analyzer = TopologyAnalyzer(distance_metric="euclidean")
        result = analyzer.compute_persistence(embeddings, max_dimension=1)

        st.write("### Real persistence-diagram summary")
        for dim, diagram in result.diagrams.items():
            st.write(
                f"H{dim}: {diagram.shape[0]} finite interval(s); "
                f"{result.essential_counts[dim]} essential (infinite-death) interval(s)"
            )
        st.caption(
            "The essential H0 interval is a mathematical artifact of every "
            "point cloud eventually merging into one component under the "
            "filtration -- it is tracked separately above, and is never "
            "counted as evidence of a morphological clone."
        )
        st.write(f"Distance metric: `{result.distance_metric}` | Filtration max: {result.filtration_max:.3f}")

        h0 = result.diagrams.get(0, np.empty((0, 2)))
        h1 = result.diagrams.get(1, np.empty((0, 2)))
        h0_entropy = compute_persistence_entropy(h0[:, 0], h0[:, 1]) if h0.size else 0.0
        h1_entropy = compute_persistence_entropy(h1[:, 0], h1[:, 1]) if h1.size else 0.0
        total_persistence = compute_total_persistence(h1[:, 0], h1[:, 1]) if h1.size else 0.0
        modularity = compute_knn_graph_modularity(embeddings, k=min(5, embeddings.shape[0] - 1))

        mdi = compute_morphological_diversity_index(
            {
                "h0_entropy": h0_entropy,
                "h1_entropy": h1_entropy,
                "total_persistence": total_persistence,
                "graph_modularity": modularity,
            }
        )
        st.write("### Morphological Diversity Index -- reported as components, not a sole composite score")
        st.json(mdi.components)
        st.caption("No combined MTDI/MDI score is shown: MEM reports the components only "
                   "(DECISIONS 2026-11-19). The weights have no validation target and the "
                   "components are on different scales.")
        st.warning(mdi.disclaimer)
        st.caption(
            "This index has NOT been shown to add information beyond simple "
            "cell-type proportions or dispersion on real data -- that question "
            "is explicitly open (contract REAL-DATA QUESTIONS) and unanswered here."
        )


def page_anomaly() -> None:
    st.subheader("Anomaly Detection (Deep SVDD) -- synthetic demo")
    st.caption(
        "Fits and scores the real, genuinely-trained Deep SVDD model (Stage 7) "
        "on SYNTHETIC demo embeddings -- not a real patient sample, not a "
        "clinical result, no detection-limit claim."
    )
    seed = st.number_input("Random seed", min_value=0, value=1, step=1, key="anomaly_seed")
    n_normal = st.slider("Synthetic 'normal' training points", 10, 100, 40)

    if st.button("Fit Deep SVDD on synthetic normals and score"):
        rng = np.random.default_rng(int(seed))
        dim = 16
        x_train = rng.normal(loc=0.0, scale=0.5, size=(n_normal, dim)).astype(np.float32)
        x_test_normal = rng.normal(loc=0.0, scale=0.5, size=(5, dim)).astype(np.float32)
        x_test_outlier = rng.normal(loc=6.0, scale=0.5, size=(5, dim)).astype(np.float32)
        x_test = np.vstack([x_test_normal, x_test_outlier])

        detector = AnomalyDetector(input_dim=dim)
        detector.fit(x_train, epochs=25)

        try:
            scores = detector.predict(x_test)
        except AnomalyDetectorNotFittedError as exc:
            st.error(f"Scoring rejected: {exc}")
            return

        df = pd.DataFrame(
            {
                "sample": [f"synthetic_test_{i}" for i in range(len(scores))],
                "group (by construction, for this demo only)": ["normal"] * 5 + ["far_outlier"] * 5,
                "raw_anomaly_score": scores,
            }
        )
        st.write("### Raw anomaly scores (no clinical threshold is defined or implied)")
        st.dataframe(df)

        collapse = detector.collapse_report
        if collapse is not None:
            if collapse.collapsed:
                st.error(f"Collapse detected: embedding std {collapse.embedding_std:.2e} < {collapse.threshold:.2e}")
            else:
                st.success(f"No collapse detected (embedding std {collapse.embedding_std:.2e}).")
        st.warning(
            "These scores come from a model trained only on this session's "
            "synthetic data. They carry no clinical meaning and must not be "
            "interpreted as a diagnosis, an MRD result, or a prevalence estimate."
        )


def page_knowledge_graph() -> None:
    st.subheader("Evidence-Backed Knowledge Graph (fictional fixture)")
    st.caption(
        "Every node and edge below is from the project's explicitly FICTIONAL "
        "fixture graph (Stage 8) -- invented disease/gene/pathway names, used "
        "only to demonstrate the schema. No real biomedical literature or "
        "pathway resource has been acquired by this project."
    )
    kg = build_fictional_fixture_graph()
    problems = kg.validate()
    if problems:
        st.error(f"Graph failed validation: {problems}")
        return
    st.success(f"Graph valid: {kg.graph.number_of_nodes()} nodes, {kg.graph.number_of_edges()} edges.")

    cluster_nodes = [n for n, d in kg.graph.nodes(data=True) if d.get("node_type") == "model_cluster"]
    if not cluster_nodes:
        st.info("No model-cluster nodes in this fixture graph.")
        return
    cluster_id = st.selectbox("Select model cluster", cluster_nodes)
    hypotheses = kg.get_hypotheses(cluster_id)
    if not hypotheses:
        st.info(f"No outgoing edges from {cluster_id} in this fixture graph.")
    else:
        df = pd.DataFrame(hypotheses)
        st.write(f"### Real edges from {cluster_id} (with real evidence/review-state fields)")
        st.dataframe(df)
        st.caption(
            "`review_status` distinguishes an AI-proposed hypothesis from a "
            "genuine human-reviewed finding -- it cannot be set to "
            "'human_reviewed' without an attached HumanReview record naming a "
            "non-AI reviewer (enforced in mem.knowledge_graph.schema, Stage 8)."
        )


def page_experiments() -> None:
    st.subheader("Pre-Specified Experiment Registry")
    st.caption(
        "The real Stage 9 registry of the project's seven named core "
        "comparisons, declared before any result exists. Status values are "
        "honest -- most are NOT_STARTED because no real dataset has been "
        "acquired (prohibited by the project contract)."
    )
    registry = build_core_comparison_registry()
    rows = []
    for entry in registry.all():
        rows.append(
            {
                "experiment_id": entry.experiment_id,
                "question": entry.question,
                "evaluation_status": entry.evaluation_status.value,
                "compute_budget": entry.compute_budget,
            }
        )
    st.dataframe(pd.DataFrame(rows))
    st.caption("Full field detail (primary endpoint, split-lock reference, seed plan, etc.) is in each entry's `to_dict()`.")


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("Morphological Evolutionary Manifold (MEM)")
    render_disclaimer()
    render_scope_footer()

    pages = {
        "Home": page_home,
        "Image Upload & QC": page_morphology,
        "Cell Detection (demo)": page_detection,
        "Topology & Diversity Index": page_topology,
        "Anomaly Detection (demo)": page_anomaly,
        "Knowledge Graph (fictional fixture)": page_knowledge_graph,
        "Experiment Registry": page_experiments,
    }
    choice = st.sidebar.selectbox("Navigation", list(pages.keys()))
    pages[choice]()


if __name__ == "__main__":
    main()
