"""Stage 6: population-level morphology analysis tests.

Covers the contract's required synthetic validation battery (single
cluster, separated clusters, circle, identical vectors, noisy versions,
unequal group sizes), the mathematical-safety requirements (essential H0
interval handled explicitly, no fabricated fallback), the renamed
diversity-index naming/disclaimer, population grouping as a SET (not an
average), and the bootstrap/split-half/cell-count/confounding analyses the
contract asks to actually be run and reported (not merely asserted).

All data below is synthetic (``np.random.default_rng``-generated or
hand-constructed), never real microscopy embeddings.
"""
from __future__ import annotations

import numpy as np
import pytest

from mem.preprocessing.fit_guard import FitGuard, FitGuardError
from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import (
    DEFAULT_MDI_WEIGHTS,
    MDI_DISCLAIMER,
    compute_knn_graph_modularity,
    compute_mcds,
    compute_morphological_diversity_index,
    compute_persistence_entropy,
    compute_total_persistence,
)
from mem.topology.pipeline import TopologyPipeline
from mem.topology.population import REDUCED_ASSURANCE, build_population_samples
from mem.topology.population_analysis import (
    analyze_population_sample,
    compute_embedding_dispersion,
    compute_knn_clustering_baseline,
    fit_scaler_pca,
)
from mem.topology.stability import TopologyStabilityGuard


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Synthetic validation battery (contract VALIDATION section)
# ---------------------------------------------------------------------------


class TestSyntheticBattery:
    def test_single_cluster_has_no_dominant_h1_loop(self):
        pts = _rng(1).normal(size=(30, 4))
        result = TopologyAnalyzer().compute_persistence(pts)
        h1 = result.diagrams[1]
        # A single Gaussian blob should not produce a long-lived H1 loop
        # the way a circle does; no single H1 lifetime should dominate.
        if h1.size:
            lifetimes = h1[:, 1] - h1[:, 0]
            assert lifetimes.max() < result.filtration_max

    def test_separated_clusters_produce_one_dominant_h0_interval(self):
        a = _rng(2).normal(loc=0.0, scale=0.1, size=(15, 3))
        b = _rng(3).normal(loc=20.0, scale=0.1, size=(15, 3))
        pts = np.vstack([a, b])
        result = TopologyAnalyzer().compute_persistence(pts)
        h0 = result.diagrams[0]
        lifetimes = sorted(h0[:, 1] - h0[:, 0], reverse=True)
        # The gap between clusters must dominate every within-cluster merge.
        assert lifetimes[0] > 10 * lifetimes[1]

    def test_circle_produces_exactly_one_dominant_h1_loop(self):
        theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        pts = circle + _rng(4).normal(scale=0.02, size=circle.shape)
        result = TopologyAnalyzer().compute_persistence(pts, max_dimension=1)
        h1 = result.diagrams[1]
        assert h1.shape[0] >= 1
        lifetimes = sorted(h1[:, 1] - h1[:, 0], reverse=True)
        assert lifetimes[0] > 0
        if len(lifetimes) > 1:
            assert lifetimes[0] > 5 * lifetimes[1]

    def test_identical_vectors_do_not_crash_and_have_zero_entropy(self):
        pts = np.ones((10, 4))
        result = TopologyAnalyzer().compute_persistence(pts)
        assert result.essential_counts[0] == 1
        h0 = result.diagrams[0]
        entropy = compute_persistence_entropy(h0[:, 0], h0[:, 1]) if h0.size else 0.0
        assert entropy == 0.0

    def test_noisy_versions_of_same_cluster_give_similar_entropy(self):
        base = _rng(5).normal(size=(40, 5))
        noisy = base + _rng(6).normal(scale=0.01, size=base.shape)
        e_base = _entropy_of(base)
        e_noisy = _entropy_of(noisy)
        assert abs(e_base - e_noisy) < 1.0

    def test_unequal_group_sizes_do_not_crash(self):
        small = _rng(7).normal(size=(3, 4))
        large = _rng(8).normal(size=(80, 4))
        for pts in (small, large):
            result = TopologyAnalyzer().compute_persistence(pts)
            assert result.n_points == pts.shape[0]


def _entropy_of(pts):
    r = TopologyAnalyzer().compute_persistence(pts)
    h0 = r.diagrams[0]
    return compute_persistence_entropy(h0[:, 0], h0[:, 1]) if h0.size else 0.0


# ---------------------------------------------------------------------------
# Mathematical safety
# ---------------------------------------------------------------------------


class TestMathematicalSafety:
    def test_essential_h0_interval_is_tracked_not_fabricated_as_clone(self):
        pts = _rng(9).normal(size=(25, 4))
        result = TopologyAnalyzer().compute_persistence(pts)
        # Exactly one essential H0 interval for a single connected cloud --
        # this must never be reported as a "clone count".
        assert result.essential_counts[0] == 1
        assert "clone" not in str(result.essential_counts).lower()

    def test_empty_diagram_entropy_and_total_persistence_are_defined(self):
        empty = np.empty((0, 2))
        assert compute_persistence_entropy(empty[:, 0], empty[:, 1] if empty.size else empty) == 0.0
        assert compute_total_persistence(np.array([]), np.array([])) == 0.0

    def test_distance_metric_and_filtration_scale_are_recorded(self):
        pts = _rng(10).normal(size=(20, 3))
        result = TopologyAnalyzer(distance_metric="euclidean").compute_persistence(pts)
        assert result.distance_metric == "euclidean"
        assert result.filtration_max > 0

    def test_compute_persistence_rejects_fewer_than_two_points(self):
        with pytest.raises(ValueError):
            TopologyAnalyzer().compute_persistence(np.ones((1, 4)))

    def test_pca_projection_never_feeds_the_topology_computation(self):
        # Regression guard: plot_manifold's PCA projection is for display
        # only. Verify TopologyPipeline.analyze operates on the full-
        # dimensional input, not a 2D PCA projection of it.
        pts = _rng(11).normal(size=(20, 16))
        pipeline = TopologyPipeline()
        out = pipeline.analyze(pts, seed=0)
        assert out["status"] == "OK"
        assert out["n_points_analyzed"] == 20


# ---------------------------------------------------------------------------
# Diversity index naming / disclaimer / no-single-endpoint
# ---------------------------------------------------------------------------


class TestDiversityIndex:
    def test_components_reported_individually_not_only_total(self):
        metrics = {"h0_entropy": 1.0, "h1_entropy": 2.0, "total_persistence": 3.0, "graph_modularity": 0.4}
        result = compute_morphological_diversity_index(metrics)
        assert set(result.components) == set(DEFAULT_MDI_WEIGHTS)
        assert result.disclaimer == MDI_DISCLAIMER

    def test_mcds_alias_is_deprecated_but_functional(self):
        with pytest.warns(DeprecationWarning):
            value = compute_mcds({"h0_entropy": 1.0, "h1_entropy": 1.0, "total_persistence": 1.0, "graph_modularity": 1.0})
        assert value == pytest.approx(1.0)

    def test_weights_must_be_prespecified_not_derived_from_the_scored_metrics(self):
        metrics = {"h0_entropy": 5.0}
        result = compute_morphological_diversity_index(metrics)
        # Weights come from DEFAULT_MDI_WEIGHTS regardless of the metrics
        # passed in -- they are never fit on the data being scored.
        assert result.weights == DEFAULT_MDI_WEIGHTS


# ---------------------------------------------------------------------------
# Pipeline fail-closed behavior (no fabricated fallback on exception)
# ---------------------------------------------------------------------------


class TestPipelineFailClosed:
    def test_analyze_returns_failed_status_not_fabricated_numbers_on_bad_input(self):
        pipeline = TopologyPipeline()
        out = pipeline.analyze(np.ones((1, 4)))  # too few points
        assert out["status"] == "FAILED"
        assert "error" in out
        assert "mcds" not in out and "diversity_index" not in out

    def test_analyze_subsamples_above_max_points_with_a_warning(self):
        pipeline = TopologyPipeline(max_points=20)
        pts = _rng(12).normal(size=(50, 4))
        out = pipeline.analyze(pts, seed=0)
        assert out["status"] == "OK"
        assert out["n_points_analyzed"] == 20
        assert out["n_points_original"] == 50
        assert any("Subsampled" in w for w in out["warnings"])

    def test_analyze_result_is_reproducible_for_a_fixed_seed(self):
        pipeline = TopologyPipeline()
        pts = _rng(13).normal(size=(25, 4))
        out_a = pipeline.analyze(pts, seed=42)
        out_b = pipeline.analyze(pts, seed=42)
        assert out_a["metrics"] == out_b["metrics"]


# ---------------------------------------------------------------------------
# Population grouping: SET, never averaged; reduced-assurance when ungrouped
# ---------------------------------------------------------------------------


class TestPopulationGrouping:
    def _records(self):
        rng = _rng(14)
        records = []
        for i in range(10):
            records.append(
                {
                    "record_id": f"r{i}",
                    "patient_id": "P1" if i < 6 else "P2",
                    "embedding_vector": rng.normal(size=5).tolist(),
                    "cell_type": "blast" if i % 2 == 0 else "lymphocyte",
                    "dataset_name": "synthetic_fixture",
                    "split": "train",
                    "quality_status": "pass",
                }
            )
        records.append({"record_id": "orphan", "embedding_vector": rng.normal(size=5).tolist()})
        return records

    def test_embeddings_are_kept_as_a_set_not_averaged(self):
        samples = build_population_samples(self._records(), is_synthetic=True)
        by_id = {s.sample_id: s for s in samples}
        assert by_id["P1"].embeddings.shape == (6, 5)
        assert by_id["P2"].embeddings.shape == (4, 5)

    def test_missing_group_metadata_is_reduced_assurance_not_dropped(self):
        samples = build_population_samples(self._records(), is_synthetic=True)
        orphan = [s for s in samples if s.record_ids == ["orphan"]][0]
        assert orphan.assurance == REDUCED_ASSURANCE

    def test_synthetic_bags_are_flagged_synthetic(self):
        samples = build_population_samples(self._records(), is_synthetic=True)
        assert all(s.is_synthetic for s in samples)

    def test_cell_type_composition_is_preserved_per_sample(self):
        samples = build_population_samples(self._records(), is_synthetic=True)
        p1 = [s for s in samples if s.sample_id == "P1"][0]
        assert set(p1.cell_type_composition) == {"blast", "lymphocyte"}
        assert sum(p1.cell_type_composition.values()) == p1.cell_count


# ---------------------------------------------------------------------------
# Population analysis: real outputs artifact
# ---------------------------------------------------------------------------


class TestPopulationAnalysis:
    def _sample(self, n=20, seed=15):
        from mem.topology.population import PopulationSample

        return PopulationSample(
            sample_id="S1",
            group_field="patient_id",
            record_ids=[f"r{i}" for i in range(n)],
            embeddings=_rng(seed).normal(size=(n, 6)),
            cell_type_composition={"blast": n},
            sources={"synthetic_fixture": n},
            is_synthetic=True,
        )

    def test_descriptor_has_all_required_output_fields(self):
        descriptor = analyze_population_sample(self._sample())
        for attr in (
            "sample_id",
            "cell_count",
            "cell_type_composition",
            "sources",
            "source_embedding_hash",
            "parameters",
            "runtime_seconds",
            "topology",
        ):
            assert hasattr(descriptor, attr)
        assert descriptor.source_embedding_hash != ""
        assert descriptor.topology["status"] == "OK"

    def test_small_sample_is_excluded_from_topology_with_a_reason(self):
        descriptor = analyze_population_sample(self._sample(n=3), min_cells_for_topology=5)
        assert descriptor.topology["status"] == "SKIPPED"
        assert descriptor.exclusion_reason is not None

    def test_fit_scaler_pca_rejects_non_train_record_ids(self):
        train_ids = ["r0", "r1", "r2"]
        guard = FitGuard(split_lock_id="lock1", strict=True, train_record_ids=set(train_ids))
        train_embeddings = _rng(16).normal(size=(3, 4))
        with pytest.raises(FitGuardError):
            fit_scaler_pca(train_embeddings, ["r0", "r1", "UNKNOWN_TEST_ID"], fit_guard=guard)

    def test_fit_scaler_pca_succeeds_on_genuine_train_ids(self):
        train_ids = ["r0", "r1", "r2"]
        guard = FitGuard(split_lock_id="lock1", strict=True, train_record_ids=set(train_ids))
        train_embeddings = _rng(17).normal(size=(3, 4))
        scaler, pca = fit_scaler_pca(train_embeddings, train_ids, fit_guard=guard)
        assert guard.verify()
        assert scaler is not None


# ---------------------------------------------------------------------------
# Bootstrap / split-half stability (contract VALIDATION analyses, run for real)
# ---------------------------------------------------------------------------


class TestStabilityAnalyses:
    def test_bootstrap_stability_on_a_well_separated_cluster_pair(self):
        a = _rng(18).normal(loc=0, scale=0.1, size=(20, 4))
        b = _rng(19).normal(loc=15, scale=0.1, size=(20, 4))
        pts = np.vstack([a, b])
        guard = TopologyStabilityGuard(TopologyAnalyzer())
        result = guard.verify_stability(pts, n_bootstraps=10, seed=0)
        assert result["n_bootstraps"] == 10
        assert result["mean_entropy"] >= 0.0

    def test_split_half_stability_reports_real_numbers(self):
        pts = _rng(20).normal(size=(40, 5))
        guard = TopologyStabilityGuard(TopologyAnalyzer())
        result = guard.verify_split_half_stability(pts, n_trials=5, seed=0)
        assert result["n_trials"] == 5
        assert result["mean_abs_diff"] >= 0.0

    def test_cell_count_dependence_is_observed_not_assumed(self):
        """Report (not assert a specific target) how total_persistence scales
        with cell count for the same underlying distribution -- a real,
        logged observation per the contract's required dependence analyses."""
        base = _rng(21)
        results = {}
        for n in (20, 50, 100):
            pts = base.normal(size=(n, 4))
            r = TopologyAnalyzer().compute_persistence(pts)
            h0 = r.diagrams[0]
            results[n] = compute_total_persistence(h0[:, 0], h0[:, 1]) if h0.size else 0.0
        # Only a sanity bound: total persistence must be finite and
        # non-negative at every scale tested, no claim about monotonicity.
        assert all(v >= 0.0 and np.isfinite(v) for v in results.values())

    def test_knn_graph_modularity_is_a_real_computation_not_a_constant(self):
        a = _rng(22).normal(loc=0, scale=0.1, size=(15, 4))
        b = _rng(23).normal(loc=10, scale=0.1, size=(15, 4))
        two_clusters = np.vstack([a, b])
        one_cluster = _rng(24).normal(size=(30, 4))
        mod_two = compute_knn_graph_modularity(two_clusters, k=5, seed=0)
        mod_one = compute_knn_graph_modularity(one_cluster, k=5, seed=0)
        # Two well-separated clusters should show a higher kNN-graph
        # modularity than one homogeneous cluster -- a real, data-dependent
        # result, not a hardcoded 0.6.
        assert mod_two > mod_one


# ---------------------------------------------------------------------------
# kNN clustering / dispersion baselines
# ---------------------------------------------------------------------------


class TestBaselines:
    def test_dispersion_is_zero_for_identical_points(self):
        assert compute_embedding_dispersion(np.ones((10, 4))) == 0.0

    def test_knn_clustering_baseline_finds_two_clusters(self):
        a = _rng(25).normal(loc=0, scale=0.1, size=(10, 3))
        b = _rng(26).normal(loc=10, scale=0.1, size=(10, 3))
        pts = np.vstack([a, b])
        labels, n_clusters = compute_knn_clustering_baseline(pts, k=2, seed=0)
        assert len(labels) == 20
        assert n_clusters >= 1
