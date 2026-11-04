import numpy as np
from typing import Dict, Any

def compute_persistence_entropy(births: np.ndarray, deaths: np.ndarray) -> float:
    """
    Computes the entropy of the persistence diagram.
    Higher entropy indicates more complex, diverse topological structures.
    """
    lifetimes = deaths - births
    # Normalize lifetimes to create a probability distribution
    prob = lifetimes / (np.sum(lifetimes) + 1e-6)

    # Shannon Entropy
    entropy = -np.sum(prob * np.log(prob + 1e-6))
    return float(entropy)

def compute_mcds(metrics: Dict[str, float]) -> float:
    """
    Computes the Morphological Clonal Diversity Score (MCDS).
    MCDS = w1*H0_entropy + w2*H1_entropy + w3*Total_Persistence + w4*Modularity
    """
    weights = {
        "h0_entropy": 0.3,
        "h1_entropy": 0.3,
        "total_persistence": 0.2,
        "modularity": 0.2
    }

    score = sum(weights[k] * metrics.get(k, 0.0) for k in weights)
    return float(score)
