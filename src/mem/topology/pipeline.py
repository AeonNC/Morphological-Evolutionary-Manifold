"""Orchestrates the TDA pipeline: persistence -> entropy/modularity -> MDI -> stability.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.

Fail-closed policy: if any stage of the analysis raises, ``analyze`` returns
a structured ``{"status": "FAILED", "error": ...}`` result. It never returns
a fabricated placeholder result dressed up as a real one -- a prior version
of this module did exactly that (a hardcoded ``mcds: 0.75`` fallback on any
exception, including a missing optional dependency), which is the kind of
silent fake-result fallback this project's governance contract prohibits.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import (
    compute_knn_graph_modularity,
    compute_morphological_diversity_index,
    compute_persistence_entropy,
    compute_total_persistence,
)
from mem.topology.stability import TopologyStabilityGuard

logger = logging.getLogger("mem.topology.pipeline")

DEFAULT_MAX_POINTS = 2000


class TopologyPipeline:
    """Runs persistence -> metrics -> MDI -> stability over an embedding set."""

    def __init__(
        self,
        config_path: str = "configs/base.yaml",
        distance_metric: str = "euclidean",
        max_points: int = DEFAULT_MAX_POINTS,
    ):
        self.config_path = config_path
        self.max_points = max_points
        self.analyzer = TopologyAnalyzer(distance_metric=distance_metric)
        self.guard = TopologyStabilityGuard(self.analyzer)

    def analyze(
        self, embeddings: np.ndarray, seed: int = 0, run_stability: bool = True
    ) -> Dict[str, Any]:
        """Run the TDA pipeline on a 2D array of embeddings (one row per cell)."""
        start = time.monotonic()
        warnings_list = []
        embeddings = np.asarray(embeddings, dtype=np.float64)

        if embeddings.ndim != 2 or embeddings.shape[0] < 2:
            return {
                "status": "FAILED",
                "error": (
                    f"analyze requires a 2D array with at least 2 points, "
                    f"got shape {getattr(embeddings, 'shape', None)}"
                ),
                "runtime_seconds": time.monotonic() - start,
            }

        n_points_original = embeddings.shape[0]
        if n_points_original > self.max_points:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n_points_original, size=self.max_points, replace=False)
            embeddings = embeddings[idx]
            warnings_list.append(
                f"Subsampled {n_points_original} -> {self.max_points} points "
                f"(max_points budget) before persistence computation."
            )

        try:
            result = self.analyzer.compute_persistence(embeddings)
            h0 = result.diagrams.get(0, np.empty((0, 2)))
            h1 = result.diagrams.get(1, np.empty((0, 2)))

            h0_entropy = compute_persistence_entropy(h0[:, 0], h0[:, 1]) if h0.size else 0.0
            h1_entropy = compute_persistence_entropy(h1[:, 0], h1[:, 1]) if h1.size else 0.0
            total_persistence = compute_total_persistence(h0[:, 0], h0[:, 1]) if h0.size else 0.0
            graph_modularity = compute_knn_graph_modularity(embeddings, seed=seed)

            metrics = {
                "h0_entropy": h0_entropy,
                "h1_entropy": h1_entropy,
                "total_persistence": total_persistence,
                "graph_modularity": graph_modularity,
                # Mathematical-safety: the essential H0 interval is a filtration
                # artifact (the whole cloud eventually merges), tracked here as a
                # count, never interpreted as a clone count or folded into the
                # finite-lifetime entropy/persistence above.
                "h0_essential_components": result.essential_counts.get(0, 0),
                "h1_pair_count": int(h1.shape[0]),
            }

            diversity = compute_morphological_diversity_index(metrics)

            stability = None
            if run_stability:
                stability = self.guard.verify_stability(embeddings, seed=seed)

            return {
                "status": "OK",
                "diversity_index": {
                    "total": diversity.total,
                    "components": diversity.components,
                    "weights": diversity.weights,
                    "disclaimer": diversity.disclaimer,
                },
                "metrics": metrics,
                "stability": stability,
                "distance_metric": result.distance_metric,
                "filtration_max": result.filtration_max,
                "n_points_analyzed": result.n_points,
                "n_points_original": n_points_original,
                "warnings": warnings_list,
                "runtime_seconds": time.monotonic() - start,
            }
        except Exception as exc:  # noqa: BLE001 - deliberately broad, but fail-closed
            logger.error("Topology analysis failed: %s", exc, exc_info=True)
            return {
                "status": "FAILED",
                "error": str(exc),
                "warnings": warnings_list,
                "runtime_seconds": time.monotonic() - start,
            }

    def plot_manifold(self, embeddings: np.ndarray, save_path: str):
        """Save a 2D PCA scatter projection of the embeddings (visualization only;
        this PCA projection is never used as the input to any topology computation
        above -- persistent homology always runs on the real embedding space)."""
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2)
        proj = pca.fit_transform(np.asarray(embeddings, dtype=np.float64))

        plt.figure(figsize=(8, 6))
        plt.scatter(proj[:, 0], proj[:, 1], alpha=0.6, c="royalblue", edgecolors="w")
        plt.title("Morphological Evolutionary Manifold (MEM) Projection (PCA, visualization only)")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(save_path)
        plt.close()
