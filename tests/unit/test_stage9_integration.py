"""Stage 9 (integration & reporting) tests.

Covers: the pre-specified experiment registry, the ablation-study
fabrication fix, patient/group-aware vs flat bootstrap resampling, and
the non-circular finalization/verification-record pipeline.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mem.governance.run_manifest import RunManifest
from mem.reporting.ablations import AblationStudy, NoAblationDataError
from mem.reporting.experiment_registry import (
    EvaluationStatus,
    ExperimentEntry,
    ExperimentRegistry,
    RegistryError,
    build_core_comparison_registry,
)
from mem.reporting.finalization import FinalizationOrderError, FinalizationPipeline
from mem.reporting.metrics import MetricAggregator, paired_bootstrap_difference
from mem.reporting.reproducibility import RunManifest as ReexportedRunManifest
from mem.reporting.reproducibility import freeze_artifacts


# ─── Experiment registry ────────────────────────────────────────────


class TestExperimentRegistry:
    def test_core_comparisons_all_registered(self):
        registry = build_core_comparison_registry()
        ids = {e.experiment_id for e in registry.all()}
        expected = {
            "cnn_vs_vit",
            "vit_vs_vit_gla",
            "ce_vs_ce_supcon",
            "raw_vs_norm_vs_aug",
            "gt_crops_vs_detected_crops",
            "topology_vs_simple_diversity",
            "deepsvdd_vs_anomaly_baselines",
        }
        assert ids == expected

    def test_entries_start_not_started(self):
        registry = build_core_comparison_registry()
        for entry in registry.all():
            assert entry.evaluation_status == EvaluationStatus.NOT_STARTED
            assert entry.run_log == []

    def test_missing_required_field_rejected(self):
        with pytest.raises(RegistryError):
            ExperimentEntry(
                experiment_id="bad",
                question="",
                primary_endpoint="x",
                datasets_labels="x",
                split_lock_ref="x",
                model_config="x",
                seed_plan="x",
                comparator="x",
                compute_budget="x",
                stopping_rule="x",
                threshold_policy="x",
                required_artifacts=["a"],
            ).validate()

    def test_duplicate_id_rejected(self):
        registry = ExperimentRegistry()
        kwargs = dict(
            experiment_id="dup",
            question="q",
            primary_endpoint="e",
            datasets_labels="d",
            split_lock_ref="s",
            model_config="m",
            seed_plan="sp",
            comparator="c",
            compute_budget="cb",
            stopping_rule="sr",
            threshold_policy="tp",
            required_artifacts=["a"],
        )
        registry.register(ExperimentEntry(**kwargs))
        with pytest.raises(RegistryError):
            registry.register(ExperimentEntry(**kwargs))

    def test_record_run_moves_status_with_honest_log(self):
        registry = build_core_comparison_registry()
        entry = registry.get("topology_vs_simple_diversity")
        entry.record_run("ran on synthetic circle fixture", EvaluationStatus.SYNTHETIC_VALIDATED)
        assert entry.evaluation_status == EvaluationStatus.SYNTHETIC_VALIDATED
        assert "synthetic circle fixture" in entry.run_log[0]
        # Untouched entries remain honest about not having been run.
        other = registry.get("cnn_vs_vit")
        assert other.evaluation_status == EvaluationStatus.NOT_STARTED


# ─── Ablation study: mock removal ───────────────────────────────────


class TestAblationStudyRealData:
    def test_empty_input_raises_not_mocks(self):
        study = AblationStudy()
        with pytest.raises(NoAblationDataError):
            study.run_all(pd.DataFrame())

    def test_missing_columns_raises(self):
        study = AblationStudy()
        bad = pd.DataFrame([{"component": "GLA", "metric_value": 0.5}])
        with pytest.raises(NoAblationDataError):
            study.run_all(bad)

    def test_real_aggregation_from_real_rows(self):
        study = AblationStudy()
        rows = pd.DataFrame(
            [
                {"component": "GLA", "metric_name": "auprc", "metric_value": v, "ablated": False}
                for v in [0.9, 0.91, 0.89]
            ]
            + [
                {"component": "GLA", "metric_name": "auprc", "metric_value": v, "ablated": True}
                for v in [0.7, 0.72, 0.68]
            ]
        )
        results = study.run_all(rows)
        assert len(results) == 1
        entry = results[0]
        assert entry["component"] == "GLA"
        assert entry["with_mean"] > entry["without_mean"]
        assert entry["p_value"] is not None

    def test_no_hardcoded_numbers_survive(self):
        """The old mock returned GLA/TDA/SupCon with fixed 0.82/0.71/etc.
        regardless of input. Feeding identical with/without values must
        now yield improvement == 0, never a fixed nonzero constant."""
        study = AblationStudy()
        rows = pd.DataFrame(
            [
                {"component": "GLA", "metric_name": "auprc", "metric_value": 0.5, "ablated": False},
                {"component": "GLA", "metric_name": "auprc", "metric_value": 0.5, "ablated": False},
                {"component": "GLA", "metric_name": "auprc", "metric_value": 0.5, "ablated": True},
                {"component": "GLA", "metric_name": "auprc", "metric_value": 0.5, "ablated": True},
            ]
        )
        results = study.run_all(rows)
        assert results[0]["improvement"] == 0.0


# ─── Patient/group-aware bootstrap ──────────────────────────────────


class TestGroupAwareBootstrap:
    def test_unit_of_independence_reported(self):
        rng = np.random.default_rng(0)
        preds = rng.random(50)
        targets = rng.integers(0, 2, size=50)
        agg = MetricAggregator(preds, targets)

        def accuracy(y_true, y_pred):
            return float(np.mean((y_pred > 0.5).astype(int) == y_true))

        _, _, unit_flat = agg.bootstrap_metric(accuracy, n_bootstraps=50, seed=0)
        assert unit_flat == "row"

        group_ids = np.repeat(np.arange(10), 5)
        _, _, unit_grouped = agg.bootstrap_metric(accuracy, n_bootstraps=50, group_ids=group_ids, seed=0)
        assert unit_grouped == "group"

    def test_grouped_ci_wider_than_flat_on_correlated_groups(self):
        """The whole point of group-aware resampling: when samples within
        a group are perfectly correlated (same patient => same outcome),
        flat row-level resampling understates variance. This demonstrates
        the risk the contract names, with real numbers, not an assertion
        of belief."""
        rng = np.random.default_rng(42)
        n_groups = 8
        per_group_value = rng.normal(loc=0.5, scale=0.2, size=n_groups)
        targets = np.repeat(per_group_value, 10)  # 10 perfectly-correlated rows per group
        preds = targets.copy()
        group_ids = np.repeat(np.arange(n_groups), 10)

        agg = MetricAggregator(preds, targets)

        def mean_metric(y_true, y_pred):
            return float(np.mean(y_pred))

        _, (flat_lo, flat_hi), _ = agg.bootstrap_metric(mean_metric, n_bootstraps=500, seed=1)
        _, (grp_lo, grp_hi), _ = agg.bootstrap_metric(
            mean_metric, n_bootstraps=500, group_ids=group_ids, seed=1
        )
        flat_width = flat_hi - flat_lo
        grp_width = grp_hi - grp_lo
        # Group-aware CI must be meaningfully wider: it resamples 8
        # independent units, not 80 fake-independent rows.
        assert grp_width > flat_width * 1.5

    def test_paired_bootstrap_difference(self):
        rng = np.random.default_rng(3)
        method_a = rng.normal(loc=0.8, scale=0.05, size=30)
        method_b = rng.normal(loc=0.7, scale=0.05, size=30)
        result = paired_bootstrap_difference(method_a, method_b, seed=0)
        assert result["mean_diff"] > 0
        assert result["unit_of_independence"] == "row"
        assert result["n_records"] == 30

    def test_mismatched_shapes_rejected(self):
        with pytest.raises(ValueError):
            paired_bootstrap_difference(np.zeros(5), np.zeros(6))


# ─── Non-circular finalization ──────────────────────────────────────


class TestFinalizationPipeline:
    def test_rejects_self_referential_inventory(self, tmp_path):
        manifest = RunManifest(run_id="r1", stage="s", mode="m", status="completed")
        pipeline = FinalizationPipeline(tmp_path, manifest)
        with pytest.raises(FinalizationOrderError):
            pipeline.finalize_manifest_and_verify(["artifact_inventory.json"])
        with pytest.raises(FinalizationOrderError):
            pipeline.finalize_manifest_and_verify(["verification_record.json"])

    def test_finalize_then_verify_roundtrip(self, tmp_path):
        (tmp_path / "metrics.json").write_text(json.dumps({"m": 1}))
        manifest = RunManifest(run_id="r2", stage="s", mode="m", status="completed")
        pipeline = FinalizationPipeline(tmp_path, manifest)
        record = pipeline.finalize_manifest_and_verify(["metrics.json", "run_manifest.json"])

        assert record.verify_integrity()
        assert record.inventory_hash

        result = FinalizationPipeline.load_and_verify(tmp_path)
        assert result["ok"] is True

    def test_detects_tampered_artifact(self, tmp_path):
        (tmp_path / "metrics.json").write_text(json.dumps({"m": 1}))
        manifest = RunManifest(run_id="r3", stage="s", mode="m", status="completed")
        pipeline = FinalizationPipeline(tmp_path, manifest)
        pipeline.finalize_manifest_and_verify(["metrics.json", "run_manifest.json"])

        (tmp_path / "metrics.json").write_text(json.dumps({"m": 999}))
        result = FinalizationPipeline.load_and_verify(tmp_path)
        assert result["ok"] is False
        assert "metrics.json" in str(result["artifact_errors"])

    def test_detects_tampered_verification_record(self, tmp_path):
        (tmp_path / "metrics.json").write_text(json.dumps({"m": 1}))
        manifest = RunManifest(run_id="r4", stage="s", mode="m", status="completed")
        pipeline = FinalizationPipeline(tmp_path, manifest)
        pipeline.finalize_manifest_and_verify(["metrics.json", "run_manifest.json"])

        record_path = tmp_path / "verification_record.json"
        data = json.loads(record_path.read_text())
        data["gate_status"] = "PASS"  # tamper with the record itself
        record_path.write_text(json.dumps(data))

        result = FinalizationPipeline.load_and_verify(tmp_path)
        assert result["ok"] is False
        assert "tampered" in result["reason"]


# ─── reproducibility.py duplicate-class fix ─────────────────────────


class TestReproducibilityReexport:
    def test_reexports_real_run_manifest(self):
        assert ReexportedRunManifest is RunManifest

    def test_no_fabricated_verified_status(self):
        """The old shallow class hardcoded status='verified' at
        construction. The real class defaults to 'pending' and only
        reaches a terminal status via an actual caller decision."""
        manifest = ReexportedRunManifest(run_id="x")
        assert manifest.status != "verified"
        assert manifest.status == "pending"

    def test_freeze_artifacts_uses_real_inventory(self, tmp_path):
        f1 = tmp_path / "ckpt1.pt"
        f1.write_bytes(b"fake-checkpoint-bytes")
        manifest = ReexportedRunManifest(run_id="y")
        inventory = freeze_artifacts([f1], manifest)
        assert "ckpt1.pt" in manifest.checkpoint_hashes
        assert len(manifest.checkpoint_hashes["ckpt1.pt"]) == 64  # sha256 hex length
        assert inventory.artifacts[0].sha256 == manifest.checkpoint_hashes["ckpt1.pt"]
