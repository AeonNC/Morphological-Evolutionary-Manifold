"""Persistent-homology analysis of an embedding point cloud.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.

Mathematical-safety notes (per the project's governance contract):

- A Vietoris-Rips filtration on ``N`` points always has exactly one
  "essential" (infinite-death) H0 interval representing the whole point
  cloud eventually merging into a single connected component. This is a
  mathematical artifact of the filtration, not evidence of a morphological
  clone, and it is tracked separately (``essential_counts``) rather than
  silently dropped or folded into the finite-lifetime diagram.
- The distance metric and the maximum filtration scale actually used are
  always recorded alongside any diagram, since persistence values are only
  meaningful relative to both.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PersistenceResult:
    """Output of a single persistent-homology computation.

    ``diagrams[dim]`` holds only the *finite* (birth, death) pairs for that
    homology dimension, shape ``(n_pairs, 2)``. The always-present essential
    interval(s) (death == inf) are counted in ``essential_counts`` and
    excluded from ``diagrams`` -- including them in a finite-lifetime
    entropy/total-persistence calculation would be mathematically undefined
    (inf - birth) and is never done.
    """

    diagrams: Dict[int, np.ndarray] = field(default_factory=dict)
    essential_counts: Dict[int, int] = field(default_factory=dict)
    distance_metric: str = "euclidean"
    filtration_max: float = 0.0
    n_points: int = 0


class TopologyAnalyzer:
    """Computes topological features of an embedding space via persistent homology."""

    def __init__(self, distance_metric: str = "euclidean"):
        self.distance_metric = distance_metric

    def compute_persistence(
        self, embeddings: np.ndarray, max_dimension: int = 1
    ) -> PersistenceResult:
        """Compute the persistence diagram(s) for H0..H{max_dimension}.

        Uses a Vietoris-Rips filtration via gudhi. Requires at least 2 points;
        raises ``ValueError`` otherwise rather than returning a fabricated
        empty-but-plausible result.
        """
        import gudhi as gd

        embeddings = np.asarray(embeddings, dtype=np.float64)
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D (N, D), got shape {embeddings.shape}")
        n_points = embeddings.shape[0]
        if n_points < 2:
            raise ValueError(
                f"compute_persistence requires at least 2 points, got {n_points}"
            )

        rips = gd.RipsComplex(points=embeddings)
        simplex_tree = rips.create_simplex_tree(max_dimension=max_dimension + 1)
        raw_persistence = simplex_tree.persistence()

        diagrams: Dict[int, list] = {d: [] for d in range(max_dimension + 1)}
        essential_counts: Dict[int, int] = {d: 0 for d in range(max_dimension + 1)}

        for dim, (birth, death) in raw_persistence:
            if dim > max_dimension:
                continue
            if death == float("inf"):
                essential_counts[dim] += 1
            else:
                diagrams[dim].append((birth, death))

        filtration_max = 0.0
        for dim in range(max_dimension + 1):
            diagrams[dim] = (
                np.array(diagrams[dim], dtype=np.float64)
                if diagrams[dim]
                else np.empty((0, 2), dtype=np.float64)
            )
            if diagrams[dim].size:
                filtration_max = max(filtration_max, float(diagrams[dim][:, 1].max()))

        return PersistenceResult(
            diagrams=diagrams,
            essential_counts=essential_counts,
            distance_metric=self.distance_metric,
            filtration_max=filtration_max,
            n_points=n_points,
        )

    def compute_betti_curve(self, embeddings: np.ndarray, resolution: int = 100) -> np.ndarray:
        """Compute the real Betti-0 (connected-component count) curve across filtration scales.

        Uses scipy's connected-components algorithm on the thresholded
        distance graph at each scale -- not an approximation.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        embeddings = np.asarray(embeddings, dtype=np.float64)
        n_points = embeddings.shape[0]
        if n_points == 0:
            return np.array([], dtype=int)
        if n_points == 1:
            return np.ones(resolution, dtype=int)

        dist_matrix = np.linalg.norm(embeddings[:, None] - embeddings[None, :], axis=-1)
        max_dist = float(np.max(dist_matrix))
        betti_zero = []
        for r in np.linspace(0, max_dist, resolution):
            adj = (dist_matrix <= r).astype(np.int8)
            np.fill_diagonal(adj, 0)
            n_components, _ = connected_components(
                csr_matrix(adj), directed=False
            )
            betti_zero.append(n_components)

        return np.array(betti_zero, dtype=int)
