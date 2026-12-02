"""Scalar summaries derived from persistence diagrams and embedding graphs.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.

Naming note: this module previously exposed a "Morphological Clonal
Diversity Score" (MCDS). That name implied a validated measure of genomic
clonal diversity, which this exploratory, morphology-only descriptor is not.
The canonical name is now ``compute_morphological_diversity_index`` /
"Morphological Diversity Index" (MDI). ``compute_mcds`` is kept as a
deprecated alias for existing callers and always carries the same
disclaimer.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

MDI_DISCLAIMER = (
    "Exploratory morphology-derived proxy; not molecularly validated."
)

DEFAULT_MDI_WEIGHTS: Dict[str, float] = {
    "h0_entropy": 0.3,
    "h1_entropy": 0.3,
    "total_persistence": 0.2,
    "graph_modularity": 0.2,
}


def compute_persistence_entropy(births: np.ndarray, deaths: np.ndarray) -> float:
    """Shannon entropy of normalized persistence (death - birth) lifetimes.

    Higher entropy indicates a more even spread of lifetimes across the
    diagram -- it is a property of the point cloud's finite persistence
    diagram, not a biological diversity claim by itself.

    Returns 0.0 for an empty diagram (no finite intervals), which is the
    well-defined convention used throughout this module: an empty diagram
    carries no information to be entropic about.
    """
    births = np.asarray(births, dtype=np.float64)
    deaths = np.asarray(deaths, dtype=np.float64)
    if births.size == 0:
        return 0.0
    lifetimes = deaths - births
    total = np.sum(lifetimes)
    if total <= 0:
        # All zero-length intervals (e.g. identical points): defined as
        # zero entropy, not a divide-by-zero fabrication.
        return 0.0
    prob = lifetimes / total
    nonzero = prob[prob > 0]
    entropy = -np.sum(nonzero * np.log(nonzero))
    return float(entropy)


def compute_total_persistence(births: np.ndarray, deaths: np.ndarray) -> float:
    """Sum of finite interval lifetimes (death - birth). 0.0 for an empty diagram."""
    births = np.asarray(births, dtype=np.float64)
    deaths = np.asarray(deaths, dtype=np.float64)
    if births.size == 0:
        return 0.0
    return float(np.sum(deaths - births))


def compute_knn_graph_modularity(
    embeddings: np.ndarray, k: int = 10, seed: int = 0
) -> float:
    """Real greedy-modularity community-detection score on a kNN graph.

    This is an actual graph-modularity computation (networkx
    ``greedy_modularity_communities`` + ``nx.algorithms.community.modularity``),
    not a placeholder constant. Returns 0.0 for fewer than 3 points or a
    graph with no edges (modularity is undefined / trivially zero there).
    """
    import networkx as nx
    from sklearn.neighbors import NearestNeighbors

    embeddings = np.asarray(embeddings, dtype=np.float64)
    n_points = embeddings.shape[0]
    if n_points < 3:
        return 0.0

    k_eff = min(k, n_points - 1)
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1).fit(embeddings)
    _, indices = nbrs.kneighbors(embeddings)

    graph = nx.Graph()
    graph.add_nodes_from(range(n_points))
    for i, row in enumerate(indices):
        for j in row[1:]:  # skip self (first neighbor)
            graph.add_edge(i, int(j))

    if graph.number_of_edges() == 0:
        return 0.0

    communities = nx.algorithms.community.greedy_modularity_communities(graph)
    return float(nx.algorithms.community.modularity(graph, communities))


@dataclass
class DiversityIndexResult:
    """Result of the Morphological Diversity Index computation.

    ``components`` always reports each weighted sub-score individually --
    the composite ``total`` is never the sole reported endpoint.
    """

    total: float
    components: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    disclaimer: str = MDI_DISCLAIMER


def compute_morphological_diversity_index(
    metrics: Dict[str, float], weights: Optional[Dict[str, float]] = None
) -> DiversityIndexResult:
    """Compute the Morphological Diversity Index (MDI) from component metrics.

    Not a reported MEM result (DECISIONS 2026-11-19): MEM reports the MTDI
    components only. The default weights are prespecified placeholders with
    no validation target, and the components are on different scales, so
    ``total`` exists for the synthetic tests only and must not be displayed
    or reported as a diversity score.

    ``weights`` must be prespecified (the default) or supplied by the caller
    from a development-set fit -- never fit on the evaluation set being
    scored. This function performs no fitting itself; it only combines
    already-computed components.
    """
    weights = dict(weights) if weights is not None else dict(DEFAULT_MDI_WEIGHTS)
    components = {k: float(metrics.get(k, 0.0)) for k in weights}
    total = sum(weights[k] * components[k] for k in weights)
    return DiversityIndexResult(total=float(total), components=components, weights=weights)


def compute_mcds(metrics: Dict[str, float]) -> float:
    """Deprecated alias for :func:`compute_morphological_diversity_index`.

    Kept only for backward compatibility with existing callers
    (``scripts/run_smoke_test.py``). New code should call
    ``compute_morphological_diversity_index`` directly and consume the full
    ``DiversityIndexResult`` (with its disclaimer and per-component
    breakdown) rather than this bare float.
    """
    warnings.warn(
        "compute_mcds is deprecated; use compute_morphological_diversity_index. "
        + MDI_DISCLAIMER,
        DeprecationWarning,
        stacklevel=2,
    )
    return compute_morphological_diversity_index(metrics).total
