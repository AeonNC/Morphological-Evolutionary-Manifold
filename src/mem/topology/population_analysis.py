"""Population-descriptor generation: PCA/clustering baselines + TDA per sample.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.

This module answers, structurally, the contract's required OUTPUTS for
Stage 6 (population descriptor table, source embedding hash, sample
membership, parameters, runtime, warnings, exclusion reasons) and wires the
"fit on train only" requirement through the existing ``FitGuard`` rather
than trusting a caller-supplied split label.

It deliberately does NOT answer the contract's "REAL-DATA QUESTIONS"
section (whether the TDA descriptor adds information beyond simple
cell-type proportions/dispersion/clustering) -- that requires real data and
is explicitly left as an open question, not assumed true, anywhere below.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mem.preprocessing.fit_guard import FitGuard
from mem.topology.pipeline import TopologyPipeline
from mem.topology.population import PopulationSample


@dataclass
class PopulationDescriptor:
    """The required per-sample output artifact."""

    sample_id: str
    cell_count: int
    cell_type_composition: Dict[str, int]
    sources: Dict[str, int]
    is_synthetic: bool
    assurance: str
    embedding_dispersion: float
    knn_cluster_labels: List[int]
    n_knn_clusters: int
    topology: Dict[str, Any]
    source_embedding_hash: str
    parameters: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)
    exclusion_reason: Optional[str] = None
    runtime_seconds: float = 0.0


def _embedding_hash(embeddings: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(embeddings).tobytes()).hexdigest()


def fit_scaler_pca(
    train_embeddings: np.ndarray,
    train_record_ids: Sequence[str],
    *,
    fit_guard: FitGuard,
    n_components: int = 2,
):
    """Fit a StandardScaler + PCA on train-split embeddings only.

    Raises ``FitGuardError`` (propagated from ``fit_guard``) if the caller
    tries to fit on anything the guard does not recognize as train. The
    returned objects are only ever applied (``.transform``), never refit,
    to validation/test data by the rest of this module.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    fit_guard.validate_fit_record_ids(list(train_record_ids))
    scaler = StandardScaler().fit(train_embeddings)
    scaled = scaler.transform(train_embeddings)
    n_components = min(n_components, scaled.shape[0], scaled.shape[1]) if scaled.size else 0
    pca = PCA(n_components=n_components) if n_components > 0 else None
    if pca is not None:
        pca.fit(scaled)
    fit_guard.record_fit(list(train_record_ids), scaler, config={"n_components": n_components})
    return scaler, pca


def compute_embedding_dispersion(embeddings: np.ndarray) -> float:
    """Mean distance of each point from the set's centroid.

    A simple, always-computable dispersion baseline reported independently
    of (not as a substitute for) the topology metrics.
    """
    if embeddings.shape[0] == 0:
        return 0.0
    centroid = embeddings.mean(axis=0)
    return float(np.mean(np.linalg.norm(embeddings - centroid, axis=1)))


def compute_knn_clustering_baseline(embeddings: np.ndarray, k: int = 5, seed: int = 0):
    """KMeans baseline clustering, used only as a reference point, never as
    "ground truth" for comparison against the TDA descriptor."""
    from sklearn.cluster import KMeans

    n_points = embeddings.shape[0]
    if n_points < 2:
        return [0] * n_points, min(1, n_points)
    n_clusters = max(1, min(k, n_points - 1))
    labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(embeddings)
    return labels.tolist(), int(len(set(labels.tolist())))


def analyze_population_sample(
    sample: PopulationSample,
    *,
    topology_pipeline: Optional[TopologyPipeline] = None,
    min_cells_for_topology: int = 5,
    seed: int = 0,
) -> PopulationDescriptor:
    """Produce the required population-descriptor artifact for one sample."""
    start = time.monotonic()
    warnings_list: List[str] = []
    exclusion_reason = None

    if sample.assurance != "FULL":
        warnings_list.append(
            f"Sample '{sample.sample_id}' has no real group metadata "
            f"({sample.assurance}); treat with reduced assurance."
        )

    embeddings = sample.embeddings
    if embeddings.shape[0] < min_cells_for_topology:
        exclusion_reason = (
            f"cell_count={embeddings.shape[0]} < min_cells_for_topology="
            f"{min_cells_for_topology}; topology skipped for this sample."
        )
        dispersion = compute_embedding_dispersion(embeddings) if embeddings.size else 0.0
        knn_labels, n_clusters = (
            compute_knn_clustering_baseline(embeddings, seed=seed) if embeddings.size else ([], 0)
        )
        topology_result: Dict[str, Any] = {"status": "SKIPPED", "reason": exclusion_reason}
    else:
        dispersion = compute_embedding_dispersion(embeddings)
        knn_labels, n_clusters = compute_knn_clustering_baseline(embeddings, seed=seed)
        pipeline = topology_pipeline or TopologyPipeline()
        topology_result = pipeline.analyze(embeddings, seed=seed)
        if topology_result.get("status") != "OK":
            warnings_list.append(f"Topology analysis did not succeed: {topology_result.get('error')}")

    descriptor = PopulationDescriptor(
        sample_id=sample.sample_id,
        cell_count=sample.cell_count,
        cell_type_composition=dict(sample.cell_type_composition),
        sources=dict(sample.sources),
        is_synthetic=sample.is_synthetic,
        assurance=sample.assurance,
        embedding_dispersion=dispersion,
        knn_cluster_labels=list(knn_labels),
        n_knn_clusters=n_clusters,
        topology=topology_result,
        source_embedding_hash=_embedding_hash(embeddings) if embeddings.size else "",
        parameters={
            "min_cells_for_topology": min_cells_for_topology,
            "seed": seed,
            "knn_k": 5,
        },
        warnings=warnings_list,
        exclusion_reason=exclusion_reason,
        runtime_seconds=time.monotonic() - start,
    )
    return descriptor
