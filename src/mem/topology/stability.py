"""Stability checks for topological signatures under resampling.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import compute_persistence_entropy


class TopologyStabilityGuard:
    """Checks whether a topological signature is stable under resampling."""

    def __init__(self, analyzer: TopologyAnalyzer):
        self.analyzer = analyzer

    def verify_stability(
        self, embeddings: np.ndarray, n_bootstraps: int = 10, seed: int = 0
    ) -> Dict[str, Any]:
        """Bootstrap (sample-with-replacement) estimate of H0-entropy variance.

        Uses a local RNG seeded explicitly so results are reproducible; does
        not mutate any global numpy random state.
        """
        embeddings = np.asarray(embeddings)
        n_points = embeddings.shape[0]
        if n_points < 2:
            raise ValueError(
                f"verify_stability requires at least 2 points, got {n_points}"
            )

        rng = np.random.default_rng(seed)
        entropies = []
        for _ in range(n_bootstraps):
            indices = rng.choice(n_points, size=n_points, replace=True)
            sample = embeddings[indices]
            result = self.analyzer.compute_persistence(sample)
            h0 = result.diagrams[0]
            entropies.append(
                compute_persistence_entropy(h0[:, 0], h0[:, 1]) if h0.size else 0.0
            )

        mean_entropy = float(np.mean(entropies))
        std_entropy = float(np.std(entropies))
        cv = std_entropy / mean_entropy if mean_entropy > 0 else 0.0

        return {
            "mean_entropy": mean_entropy,
            "std_entropy": std_entropy,
            "cv": cv,
            "n_bootstraps": n_bootstraps,
            "stable": cv < 0.15,
        }

    def verify_split_half_stability(
        self, embeddings: np.ndarray, n_trials: int = 10, seed: int = 0
    ) -> Dict[str, Any]:
        """Split-half stability: compare H0-entropy of disjoint random halves.

        A genuinely stable signature should give similar entropy on each
        half across repeated random splits; this reports the mean absolute
        difference and does not presuppose a pass/fail threshold on its own
        (it is a diagnostic, reported alongside the bootstrap check).
        """
        embeddings = np.asarray(embeddings)
        n_points = embeddings.shape[0]
        if n_points < 4:
            raise ValueError(
                f"verify_split_half_stability requires at least 4 points, got {n_points}"
            )

        rng = np.random.default_rng(seed)
        diffs = []
        half = n_points // 2
        for _ in range(n_trials):
            perm = rng.permutation(n_points)
            a, b = embeddings[perm[:half]], embeddings[perm[half : 2 * half]]
            ra, rb = self.analyzer.compute_persistence(a), self.analyzer.compute_persistence(b)
            ea = compute_persistence_entropy(ra.diagrams[0][:, 0], ra.diagrams[0][:, 1]) if ra.diagrams[0].size else 0.0
            eb = compute_persistence_entropy(rb.diagrams[0][:, 0], rb.diagrams[0][:, 1]) if rb.diagrams[0].size else 0.0
            diffs.append(abs(ea - eb))

        return {
            "mean_abs_diff": float(np.mean(diffs)),
            "max_abs_diff": float(np.max(diffs)),
            "n_trials": n_trials,
        }
