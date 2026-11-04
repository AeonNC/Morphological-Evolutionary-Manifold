import numpy as np
from typing import List, Dict, Any
from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import compute_persistence_entropy

class TopologyStabilityGuard:
    """
    Ensures topological signatures are stable across sampling and seeds.
    """
    def __init__(self, analyzer: TopologyAnalyzer):
        self.analyzer = analyzer

    def verify_stability(self, embeddings: np.ndarray, n_bootstraps: int = 10) -> Dict[str, Any]:
        """
        Performs bootstrap sampling to check the variance of persistence entropy.
        """
        entropies = []
        for i in range(n_bootstraps):
            # Random sample with replacement
            indices = np.random.choice(len(embeddings), size=len(embeddings), replace=True)
            sample = embeddings[indices]

            births, deaths = self.analyzer.compute_persistence(sample)
            entropies.append(compute_persistence_entropy(births, deaths))

        return {
            "mean_entropy": np.mean(entropies),
            "std_entropy": np.std(entropies),
            "cv": np.std(entropies) / (np.mean(entropies) + 1e-6),
            "stable": (np.std(entropies) / np.mean(entropies)) < 0.15 # Stability threshold
        }
