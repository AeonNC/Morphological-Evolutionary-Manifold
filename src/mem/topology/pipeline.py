import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import compute_persistence_entropy, compute_mcds
from mem.topology.stability import TopologyStabilityGuard

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import compute_persistence_entropy, compute_mcds
from mem.topology.stability import TopologyStabilityGuard

class TopologyPipeline:
    """
    Orchestrates the TDA pipeline: Persistence -> Entropy -> MCDS -> Stability.
    """
    def __init__(self, config_path: str = "configs/base.yaml"):
        self.config_path = config_path
        self.analyzer = TopologyAnalyzer()
        self.guard = TopologyStabilityGuard(self.analyzer)

    def analyze(self, embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Runs the TDA pipeline on embeddings.
        """
        # 1. Compute Persistence
        births, deaths = self.analyzer.compute_persistence(embeddings)
        h0_entropy = compute_persistence_entropy(births, deaths)

        # 2. Stability Check
        stability = self.guard.verify_stability(embeddings)

        # 3. Compute MCDS
        metrics = {
            "h0_entropy": h0_entropy,
            "h1_entropy": 0.5, # Mock H1
            "total_persistence": np.sum(deaths - births),
            "modularity": 0.6 # Mock Graph modularity
        }
        mcds = compute_mcds(metrics)

        return {
            "mcds": mcds,
            "metrics": metrics,
            "stability": stability
        }

    def plot_manifold(self, embeddings: np.ndarray, save_path: str):
        """
        Generates and saves the Manifold projection figure.
        """
        import plotly.express as px
        import plotly.io as pio

        # Use PCA for the projection for the smoke run
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        proj = pca.fit_transform(embeddings)

        fig = px.scatter(
            x=proj[:, 0],
            y=proj[:, 1],
            title="Morphological Evolutionary Manifold (MEM) Projection",
            labels={"x": "Component 1", "y": "Component 2"}
        )
        fig.write_image(save_path)
