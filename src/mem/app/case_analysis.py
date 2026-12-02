"""Case-level MEM analysis for one smear field or a set of fields (Research Use Only).

Brings MEM's branches into the reviewer-facing output, each labelled with its evidence status:
- **Findings** (`abnormal_findings`): counts and 95 % Wilson intervals of leukaemia-relevant cell
  types among the suggestions, a *case-level "candidate abnormal cells" review flag, and how likely
  a population of a given size is to be missed with this many cells. The flag is a screening
  aid for referral, not a diagnosis; its threshold comes from one Layer 13 cohort (see FLAG_STATUS).
- **Diversity** (`diversity`, Branch A): Shannon entropy of the provisional differential
  (classify-then-count, the strongest Layer 08 descriptor) and, when available, persistence
  entropy of the cell embeddings (exploratory; Layer 08 found it adds little for EfficientNet).
- **Rare-cell screening** (`rare_cell_scores`, Branch C): per-cell atypicality from the mean
  similarity to the 5 nearest training cells (kNN-5, the best Layer 09 detector), expressed as a
  percentile of validation cells.
- **Biology-prior context** (`biology_context`, Branch B): cohort-level literature associations
  from the Layer 10 knowledge graph for suggested abnormal cell types, with provenance. Nothing
  here says anything about this patient's genetics.

Pure NumPy/stdlib (gudhi optional), unit-tested.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Cell types whose presence in peripheral blood warrants haematology review for a possible
# leukaemia/lymphoma. A finding is a reason to refer, never a diagnosis.
SUSPICIOUS = {
    "myeloblast": "blasts (immature myeloid cells)",
    "promyelocyte_atypical": "atypical promyelocytes",
    "hairy_cell": "hairy cells",
    "lymphocyte_neoplastic": "atypical (neoplastic-appearing) lymphocytes",
}
# Findings that can accompany leukaemia but also occur in reactive or other states.
SUPPORTIVE = {
    "promyelocyte": "promyelocytes (immature granulocytes)",
    "myelocyte": "myelocytes (immature granulocytes)",
    "metamyelocyte": "metamyelocytes (immature granulocytes)",
    "normoblast": "nucleated red cells",
}
# Case-level flag parameters, from Layer 13 (DECISIONS 2026-11-18; runs/layer13_posthoc.json).
# The pre-registered "any single suspicious cell" rule was refuted: it fired on 53 of 60 control
# patients (specificity 0.12). The fraction of suspicious cells separated 32 RUNX1::RUNX1T1 AML
# patients from 60 controls (AUROC 1.00; nested-CV flag at this rule: sensitivity 0.91, specificity 1.00).
CASE_FRACTION_THRESHOLD = 0.104  # P2 rule (training sensitivity >= 0.95) applied to all 92 patients
CASE_MIN_CELLS = 25  # P1: with 25 cells per patient, median AUROC 0.99 (2.5th percentile 0.96)
FLAG_STATUS = ("Case-level review flag from the fraction of suspicious cell suggestions. Threshold and minimum cell "
               "count were set on 92 patients from one laboratory (MLL-Helmholtz: one AML subtype, RUNX1::RUNX1T1, "
               "vs controls) and have not been validated on other subtypes, laboratories or smear fields. In that cohort, "
               "simple image statistics also separated the groups, so the threshold may reflect cohort differences "
               "rather than leukaemic morphology. It recommends "
               "expert review; it is not a leukaemia diagnosis, an MRD result or any clinical conclusion.")
LABEL_NOTE = ("Cell-type names are the reference dataset's categories, not morphological findings. In Layer 13 most of "
              "the AML signal came from cells the model assigns to 'atypical promyelocyte', although the AML subtype "
              "tested was not promyelocytic leukaemia: read such suggestions as 'abnormal immature myeloid-looking cell'.")
BLAST_NOTE = ("For orientation: a blast proportion of at least 20 % in blood or marrow is a classic "
              "criterion for acute leukaemia, but thresholds differ by classification and genetic subtype, "
              "and a single field is far too few cells to apply it.")


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    """95 % Wilson score interval for a proportion k/n (well behaved for small n and k = 0)."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def miss_probability(n: int, true_fraction: float) -> float:
    """Chance that none of n independent cells shows a population making up true_fraction."""
    return (1.0 - true_fraction) ** n


def case_flag(n_cells: int, n_suspicious: int, threshold: float = CASE_FRACTION_THRESHOLD,
              min_cells: int = CASE_MIN_CELLS) -> str:
    """Case-level review state from the number of analysed cells and suspicious suggestions.

    Order matters: no cells -> too few cells -> fraction at/above threshold -> some suspicious
    cells below it -> none. Too few cells takes precedence over the fraction because, with a
    handful of cells, one misclassification moves the fraction by tens of percent.
    """
    if n_cells == 0:
        return "no_cells"
    if n_cells < min_cells:
        return "insufficient_cells"
    frac = n_suspicious / n_cells
    if frac >= threshold:
        return "candidate_abnormal_cells"
    return "isolated_findings" if n_suspicious > 0 else "none_seen"


def abnormal_findings(calls: Sequence[Any], min_prob: float = 0.5) -> Dict[str, Any]:
    """Leukaemia-relevant findings among the suggestions. Counts use the suggested label; a soft
    count (sum of calibrated probabilities) is reported alongside to reflect uncertainty."""
    n = len(calls)
    rows = []
    for label, desc in {**SUSPICIOUS, **SUPPORTIVE}.items():
        hard = [c for c in calls if c.label == label and c.prob >= min_prob]
        soft = float(sum(p for c in calls for (l, p) in c.top3 if l == label))
        if not hard and soft < 0.5:
            continue
        rows.append({"label": label, "description": desc, "suspicious": label in SUSPICIOUS,
                     "n_cells": len(hard), "percent": round(100 * len(hard) / n, 1) if n else 0.0,
                     "ci95_percent": [round(100 * v, 1) for v in wilson(len(hard), n)],
                     "soft_count": round(soft, 2),
                     "cell_indices": [c.cell_index for c in hard]})
    susp = [r for r in rows if r["suspicious"] and r["n_cells"] > 0]
    n_susp = sum(r["n_cells"] for r in susp)
    flag = case_flag(n, n_susp)
    listing = "; ".join(
        f"{r['n_cells']} of {n} cells suggested as {r['description']} ({r['percent']} %, 95 % CI "
        f"{r['ci95_percent'][0]}–{r['ci95_percent'][1]} %)" for r in susp)
    frac_txt = f"{100 * n_susp / n:.1f} %" if n else "n/a"
    thr_txt = f"{100 * CASE_FRACTION_THRESHOLD:.1f} %"
    if flag == "no_cells":
        text = "No white cells detected; no screening statement is possible."
    elif flag == "insufficient_cells":
        text = (f"Only {n} {'cell' if n == 1 else 'cells'} analysed; the case-level flag needs at least {CASE_MIN_CELLS}. "
                + (f"Cells to review: {listing}. " if susp else "")
                + "Add fields from the same smear before drawing any case-level impression.")
    elif flag == "candidate_abnormal_cells":
        text = (f"Candidate abnormal cells: {frac_txt} of {n} cells are suggested as leukaemia-associated types, at or above "
                f"the {thr_txt} review threshold. {listing}. Expert haematology review of the smear is recommended; "
                "confirm each flagged cell first.")
    elif flag == "isolated_findings":
        text = (f"Isolated suspicious suggestions ({frac_txt} of {n} cells), below the {thr_txt} review threshold: {listing}. "
                "Single misclassified cells are common in normal blood (in Layer 13, 53 of 60 control patients had at least "
                "one). Please review these cells; the case-level fraction does not by itself suggest leukaemia.")
    else:
        text = (f"No candidate abnormal cell types among the {n} detected {'cell' if n == 1 else 'cells'}. This does not exclude "
                f"disease: with {n} {'cell' if n == 1 else 'cells'}, a population making up 5 % of white cells would be missed "
                f"{100 * miss_probability(n, 0.05):.0f} % of the time, and one making up 1 % would be missed "
                f"{100 * miss_probability(n, 0.01):.0f} % of the time.")
    blast = next((r for r in rows if r["label"] == "myeloblast"), None)
    return {"flag": flag, "statement": text, "status": FLAG_STATUS, "label_note": LABEL_NOTE, "n_cells": n,
            "n_suspicious": n_susp, "suspicious_fraction": round(n_susp / n, 4) if n else None,
            "case_threshold": CASE_FRACTION_THRESHOLD, "case_min_cells": CASE_MIN_CELLS, "findings": rows,
            "blast_percent": blast["percent"] if blast else 0.0,
            "blast_ci95_percent": blast["ci95_percent"] if blast else [round(100 * v, 1) for v in wilson(0, n)],
            "blast_note": BLAST_NOTE}


def shannon_entropy(counts: Sequence[int]) -> float:
    c = np.asarray([x for x in counts if x > 0], dtype=float)
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    return abs(float(-(p * np.log(p)).sum()))


def persistence_entropy_h0_h1(emb: np.ndarray) -> Optional[Dict[str, float]]:
    """Persistence entropy of H0/H1 (Vietoris–Rips on unit-normalised embeddings). None if gudhi
    is unavailable. Exploratory: Layer 08 showed raw values track cell count."""
    try:
        import gudhi  # noqa: F401
    except ImportError:
        return None
    import gudhi
    x = np.asarray(emb, dtype=np.float64)
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    st = gudhi.RipsComplex(points=x, max_edge_length=2.0).create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    out = {}
    for dim in (0, 1):
        iv = np.asarray(st.persistence_intervals_in_dimension(dim))
        if iv.size == 0:
            out[f"h{dim}_persistence_entropy"] = 0.0
            continue
        life = iv[:, 1] - iv[:, 0]
        life = life[np.isfinite(life) & (life > 0)]
        out[f"h{dim}_persistence_entropy"] = shannon_entropy_continuous(life)
    return out


def shannon_entropy_continuous(life: np.ndarray) -> float:
    if life.size == 0 or life.sum() <= 0:
        return 0.0
    p = life / life.sum()
    return float(-(p * np.log(p)).sum())


def diversity(calls: Sequence[Any], embeddings: Optional[np.ndarray] = None, min_cells_topology: int = 20) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for c in calls:
        counts[c.label] = counts.get(c.label, 0) + 1
    h = shannon_entropy(list(counts.values()))
    out: Dict[str, Any] = {
        "n_cells": len(calls), "n_cell_types": len(counts), "shannon_entropy": round(h, 3),
        "max_entropy_for_types": round(math.log(len(counts)), 3) if counts else 0.0,
        "method": "classify-then-count (Shannon entropy of the provisional differential); strongest Layer 08 descriptor",
        "measure_name": "Morphological Topological Diversity Index (MTDI) components; formerly MCDS. Exploratory: "
                        "not genomic clonality and not a clinical biomarker.",
        "topology": None,
        "topology_note": ("Exploratory. Layer 08: persistence descriptors mostly track cell count and add "
                          "+0.001 to +0.002 R² over classify-then-count on EfficientNet-B0 embeddings."),
    }
    if embeddings is not None and len(calls) >= 2:
        e = np.asarray(embeddings, dtype=np.float64)
        e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)
        sim = e @ e.T
        iu = np.triu_indices(len(e), 1)
        out["embedding_dispersion"] = round(float((1.0 - sim[iu]).mean()), 4)
        out["dispersion_note"] = "mean pairwise cosine distance of cell embeddings (Layer 08 dispersion baseline)"
    if embeddings is not None and len(calls) >= min_cells_topology:
        out["topology"] = persistence_entropy_h0_h1(embeddings)
    elif embeddings is not None:
        out["topology_note"] += f" Not computed: fewer than {min_cells_topology} cells."
    if len(calls) < 50:
        out["caution"] = f"Diversity from {len(calls)} {'cell' if len(calls) == 1 else 'cells'} is unstable; pool several fields."
    return out


RARE_FPR = 0.01  # validation-selected operating point: 1 % of validation cells flagged


def rare_cell_summary(scores: Sequence[Dict[str, Any]], val_knn5_similarity: Optional[Sequence[float]]) -> Dict[str, Any]:
    """Validation-selected threshold (1st percentile of val kNN-5 similarity), flagged count and a
    ranked list of the most unusual cells. Candidate rare cells, not a diagnosis or MRD result."""
    if val_knn5_similarity is None or len(val_knn5_similarity) == 0:
        return {"threshold": None, "note": "no validation reference configured; no threshold applied"}
    thr = float(np.quantile(np.asarray(val_knn5_similarity, dtype=float), RARE_FPR))
    scored = [s for s in scores if s["knn5_similarity"] is not None]
    flagged = [s for s in scored if s["knn5_similarity"] < thr]
    return {"threshold_knn5_similarity": round(thr, 4),
            "threshold_provenance": f"{RARE_FPR:.0%} quantile of validation kNN-5 similarity (n = {len(val_knn5_similarity)}), "
                                    "same checkpoint; expected to flag about 1 % of ordinary validation cells",
            "n_scored": len(scored), "n_flagged": len(flagged),
            "fraction_flagged": round(len(flagged) / len(scored), 4) if scored else None,
            "aggregation": "per field: count of cells below the threshold (no bag-level alert rule is applied)",
            "ranked_most_unusual": [s["cell_index"] for s in sorted(scored, key=lambda s: s["knn5_similarity"])][:10],
            "wording": "candidate rare / morphologically unusual cells; not leukaemia, not MRD"}


def rare_cell_scores(calls: Sequence[Any], val_knn5_similarity: Optional[Sequence[float]]) -> List[Dict[str, Any]]:
    """Per-cell atypicality: mean similarity to its 5 nearest training cells, as the percentile of
    validation cells that are *more typical* (higher similarity). 99 = more unusual than 99 % of
    validation cells. Uses the neighbours already found for the explanation."""
    ref = np.sort(np.asarray(val_knn5_similarity, dtype=float)) if val_knn5_similarity is not None else None
    out = []
    for c in calls:
        if not c.neighbours:
            out.append({"cell_index": c.cell_index, "knn5_similarity": None, "atypicality_percentile": None})
            continue
        s = float(np.mean([n[2] for n in c.neighbours]))
        pct = None if ref is None or ref.size == 0 else round(100.0 * float(np.mean(ref > s)), 1)
        out.append({"cell_index": c.cell_index, "knn5_similarity": round(s, 4), "atypicality_percentile": pct})
    return out


def load_kg(nodes_csv: Path, edges_csv: Path):
    nodes = {r["node_id"]: r for r in csv.DictReader(Path(nodes_csv).open(encoding="utf-8"))}
    edges = list(csv.DictReader(Path(edges_csv).open(encoding="utf-8")))
    return nodes, edges


def biology_context(labels: Sequence[str], nodes: Dict[str, Dict[str, str]], edges: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Two-hop literature context for each suggested label: label -> (hypothesis link) -> entity ->
    (association) -> alteration/morphology. Every step keeps its evidence and review status."""
    out = []
    for lab in sorted(set(labels)):
        nid = f"label:mll23:{lab}"
        if nid not in nodes:
            continue
        for e1 in (e for e in edges if e["source_id"] == nid):
            ent = e1["target_id"]
            hops = [{"edge": e1["edge_type"], "to": nodes.get(ent, {}).get("label", ent),
                     "evidence": e1["evidence_locator"], "review_status": e1["review_status"],
                     "association_type": e1["association_type"]}]
            for e2 in (e for e in edges if e["source_id"] == ent and e["target_id"] != nid):
                hops.append({"edge": e2["edge_type"], "to": nodes.get(e2["target_id"], {}).get("label", e2["target_id"]),
                             "evidence": f"{e2['evidence_source']}: {e2['evidence_locator']}",
                             "review_status": e2["review_status"], "association_type": e2["association_type"]})
            out.append({"label": lab, "path": hops,
                        "disclaimer": "Cohort-level literature context only. This image says nothing about the "
                                      "patient's genetics; molecular tests are required."})
    return out


def embedding_map_png(ref_emb: np.ndarray, ref_labels: Sequence[int], names: Sequence[str],
                      cell_emb: Optional[np.ndarray], cell_indices: Sequence[int], max_ref: int = 4000,
                      seed: int = 0) -> Optional[bytes]:
    """2-D map of the classifier's embedding space: training reference cells (PCA fitted on them only)
    coloured by class, with this image's cells as numbered black stars. Returns PNG bytes."""
    try:
        import io

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    rng = np.random.default_rng(seed)
    e = np.asarray(ref_emb, dtype=np.float64)
    e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)
    idx = rng.choice(len(e), size=min(max_ref, len(e)), replace=False)
    sub, lab = e[idx], np.asarray(ref_labels)[idx]
    mu = sub.mean(0)
    _, _, vt = np.linalg.svd(sub - mu, full_matrices=False)
    proj = (sub - mu) @ vt[:2].T
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=110)
    cmap = plt.get_cmap("tab20")
    for k, n in enumerate(names):
        m = lab == k
        if m.any():
            ax.scatter(proj[m, 0], proj[m, 1], s=4, alpha=0.35, color=cmap(k % 20), label=n.replace("_", " "))
    if cell_emb is not None and len(cell_emb):
        c = np.asarray(cell_emb, dtype=np.float64)
        c = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-12, None)
        pc = (c - mu) @ vt[:2].T
        ax.scatter(pc[:, 0], pc[:, 1], s=160, marker="*", color="black", edgecolor="white", linewidth=0.8, zorder=5)
        for (x, y), i in zip(pc, cell_indices):
            ax.annotate(str(i), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=9, weight="bold")
    ax.set_title("Where this image's cells (★) sit among training cells\n(classifier embedding, PCA fitted on training cells)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=6, markerscale=3, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def build_case_analysis(calls: Sequence[Any], embeddings: Optional[np.ndarray] = None,
                        val_knn5_similarity: Optional[Sequence[float]] = None,
                        kg: Optional[tuple] = None) -> Dict[str, Any]:
    """All case-level MEM outputs for one analysis, JSON-serialisable."""
    emb = embeddings if embeddings is not None and getattr(embeddings, "size", 0) else None
    return {
        "findings": abnormal_findings(calls),
        "diversity": diversity(calls, emb),
        "rare_cell": rare_cell_scores(calls, val_knn5_similarity),
        "rare_cell_summary": rare_cell_summary(rare_cell_scores(calls, val_knn5_similarity), val_knn5_similarity),
        "biology_context": biology_context([c.label for c in calls], *kg) if kg else [],
    }
