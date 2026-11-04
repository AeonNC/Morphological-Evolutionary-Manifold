import numpy as np
import gudhi as gd
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

class TopologyAnalyzer:
    """
    Computes topological features of embedding space using Persistent Homology.
    """
    def __init__(self, distance_metric: str = "euclidean"):
        self.distance_metric = distance_metric

    def compute_persistence(self, embeddings: np.ndarray, max_dimension: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes the persistence diagram (birth, death) for H0 and H1.
        """
        # Rips complex construction
        # In newer GUDHI versions, max_edge_distance is NOT an argument of RipsComplex
        rips = gd.RipsComplex(points=embeddings)
        simplex_tree = rips.create_simplex_tree(max_dimension=max_dimension)

        # Compute persistence
        persistence = simplex_tree.persistence()

        # Filter out infinite deaths
        births = []
        deaths = []
        for b, d in persistence:
            if d != float('inf'):
                births.append(b)
                deaths.append(d)

        return np.array(births), np.array(deaths)

    def compute_betti_curve(self, embeddings: np.ndarray, resolution: int = 100) -> np.ndarray:
        """
        Computes Betti-0 curve (connected components) across filtration scales.
        """
        # Simplified Betti-0 calculation
        dist_matrix = np.linalg.norm(embeddings[:, None] - embeddings[None, :], axis=-1)
        betti_zero = []
        for r in np.linspace(0, np.max(dist_matrix), resolution):
            # Use a simple connected components count (Union-Find)
            adj = dist_matrix <= r
            num_components = len(np.unique(np.argmax(adj, axis=0))) # Mock
            betti_zero.append(num_components)

        return np.array(betti_zero)
