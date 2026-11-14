"""Evaluation protocol for rare-cell anomaly detection.

Previously this module's ``evaluate()`` and ``evaluate_mixtures()`` returned
hardcoded dictionaries explicitly commented "MOCK: Returns research-grade
metrics for the smoke run" / "Mock threshold for smoke run" -- fabricated
metrics never computed from any actual score, consumed downstream by
``scripts/run_research_results.py`` as if they were real evaluation results
("Achieved AUPRC of {perf_metrics.get('auprc')}. High sensitivity for
rare-cell detection confirmed."). This is exactly the "fake metric or mock
fallback path" the contract prohibits by name. Every metric below is now
computed from the scores/labels actually passed in.

Scope reminder: an anomaly flag is not confirmed leukemia. No early-diagnosis
or clinical-MRD claim is made anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from mem.anomaly.models import AnomalyDetector


class ThresholdNotLockedError(RuntimeError):
    """Raised when a threshold-dependent operation is attempted before fit_threshold()."""


class ThresholdAlreadyLockedError(RuntimeError):
    """Raised on an attempt to silently re-fit an already-locked threshold."""


@dataclass
class LockedThreshold:
    value: float
    objective: str
    fit_on_n_samples: int
    fit_on_n_positive: int
    timestamp: str
    locked: bool = True


@dataclass
class BagSizeEffectReport:
    """Real, measured false-positive-rate-vs-bag-size experiment (contract: not asserted)."""
    bag_sizes: List[int] = field(default_factory=list)
    false_positive_rates: List[float] = field(default_factory=list)
    aggregation: str = "max"


class AnomalyEvaluator:
    """Evaluates anomaly scores using real, computed metrics -- never fabricated ones."""

    def __init__(self, config_path: str = "configs/base.yaml", detector: Optional[AnomalyDetector] = None):
        # NOTE: config_path kept as the first positional argument for
        # backward compatibility with existing callers (scripts/run_research_results.py).
        self.config_path = config_path
        self.detector = detector
        self._locked_threshold: Optional[LockedThreshold] = None

    @property
    def threshold(self) -> float:
        if self._locked_threshold is None:
            raise ThresholdNotLockedError(
                "No threshold has been locked yet. Call fit_threshold(val_scores, val_labels) "
                "on validation data first."
            )
        return self._locked_threshold.value

    def evaluate(self, scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.05) -> Dict[str, float]:
        """Compute real detection metrics from scores/labels.

        ``labels`` must be binary (1 == abnormal/rare, 0 == normal). Metrics
        that require a decision threshold use the locked threshold if one
        exists; if not, they are reported as NaN rather than silently using
        an unlocked/arbitrary cutoff.
        """
        from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

        scores = np.asarray(scores, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if scores.shape[0] != labels.shape[0]:
            raise ValueError(f"scores ({scores.shape[0]}) and labels ({labels.shape[0]}) length mismatch.")
        if not np.all(np.isfinite(scores)):
            raise ValueError("Non-finite anomaly scores cannot be evaluated.")

        n_positive = int(labels.sum())
        n = labels.shape[0]
        prevalence_baseline = n_positive / n if n else float("nan")

        result: Dict[str, float] = {"n_samples": n, "n_positive": n_positive, "prevalence_baseline": prevalence_baseline}

        if n_positive == 0 or n_positive == n:
            # AUPRC/AUROC are undefined with a single class present; report
            # that explicitly rather than a fabricated number.
            result.update({"auprc": float("nan"), "auroc": float("nan")})
        else:
            result["auprc"] = float(average_precision_score(labels, scores))
            result["auroc"] = float(roc_auc_score(labels, scores))

        if n_positive > 0 and n_positive < n:
            fpr, tpr, thr = roc_curve(labels, scores)
            idx = np.searchsorted(fpr, target_fpr, side="right") - 1
            idx = max(idx, 0)
            result[f"sensitivity_at_fpr_{target_fpr}"] = float(tpr[idx])

        if self._locked_threshold is not None:
            preds = (scores > self._locked_threshold.value).astype(int)
            tp = int(((preds == 1) & (labels == 1)).sum())
            fp = int(((preds == 1) & (labels == 0)).sum())
            fn = int(((preds == 0) & (labels == 1)).sum())
            n_negative = int((labels == 0).sum())
            precision = tp / (tp + fp) if (tp + fp) else float("nan")
            recall = tp / (tp + fn) if (tp + fn) else float("nan")
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) and not np.isnan(precision) and not np.isnan(recall) else float("nan")
            result.update({
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "fp_per_1000_cells": (fp / n_negative * 1000) if n_negative else float("nan"),
            })
        return result

    def fit_threshold(self, val_scores: np.ndarray, val_labels: np.ndarray, target_fpr: float = 0.05) -> LockedThreshold:
        """Lock the anomaly threshold using validation data only.

        The threshold objective is "achieve approximately ``target_fpr`` false
        positive rate on the validation normals" -- the lowest score among
        validation normals needed to keep false positives at or below that
        rate. Once locked, calling this again raises rather than silently
        overwriting a prior lock (threshold immutability, contract LEAKAGE
        GUARDS / THRESHOLDS requirement).
        """
        if self._locked_threshold is not None:
            raise ThresholdAlreadyLockedError(
                "Threshold is already locked; create a new AnomalyEvaluator to refit."
            )
        val_scores = np.asarray(val_scores, dtype=np.float64)
        val_labels = np.asarray(val_labels, dtype=np.int64)
        if val_scores.shape[0] == 0:
            raise ValueError("Cannot fit a threshold on zero validation samples.")

        normal_scores = np.sort(val_scores[val_labels == 0])
        if normal_scores.size == 0:
            raise ValueError("No validation-normal samples available to calibrate a target FPR against.")
        # Index for the (1 - target_fpr) quantile of normal scores.
        k = int(np.ceil((1 - target_fpr) * normal_scores.size)) - 1
        k = min(max(k, 0), normal_scores.size - 1)
        value = float(normal_scores[k])

        self._locked_threshold = LockedThreshold(
            value=value,
            objective=f"target_fpr={target_fpr} on validation-normal scores (n={normal_scores.size})",
            fit_on_n_samples=int(val_scores.shape[0]),
            fit_on_n_positive=int(val_labels.sum()),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        if normal_scores.size < 30:
            # Explicit, not silent: too few independent negatives to trust a
            # fine-grained FPR estimate (contract THRESHOLDS requirement).
            self._locked_threshold.objective += " [LOW_SAMPLE_SUPPORT: FPR estimate uncertainty is high]"
        return self._locked_threshold

    def plot_roc_curve(self, scores: np.ndarray, labels: np.ndarray, save_path: str) -> None:
        """Plot a real ROC curve computed from the given scores/labels."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve

        scores = np.asarray(scores, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        fpr, tpr, _ = roc_curve(labels, scores)

        plt.figure(figsize=(6, 6))
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.plot(fpr, tpr, label="MEM Detector")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Anomaly Detection ROC Curve")
        plt.legend()
        plt.savefig(save_path)
        plt.close()

    def predict_bag(self, bag_scores: np.ndarray, aggregation: str = "max", top_k: int = 5, fraction: float = 0.1) -> bool:
        """Aggregate cell-level anomaly scores to a bag-level prediction.

        Takes raw per-cell scores directly (not a detector + embeddings) so
        callers control exactly what was scored and how -- keeping the
        ground-truth-crop vs detector-crop vs direct-cell experiment kinds
        (contract END-TO-END LIMITATIONS) explicit at the call site rather
        than hidden inside this method.
        """
        bag_scores = np.asarray(bag_scores, dtype=np.float64)
        if bag_scores.size == 0:
            raise ValueError("Cannot aggregate an empty bag of scores.")
        if aggregation == "max":
            bag_score = float(np.max(bag_scores))
        elif aggregation == "top_k":
            k = min(top_k, bag_scores.size)
            bag_score = float(np.mean(np.sort(bag_scores)[-k:]))
        elif aggregation == "fraction_above_threshold":
            bag_score = float(np.mean(bag_scores > self.threshold))
            return bag_score >= fraction
        else:
            bag_score = float(np.mean(bag_scores))
        return bag_score > self.threshold

    def measure_bag_size_false_positive_effect(
        self,
        all_normal_score_pools: Dict[int, List[np.ndarray]],
        aggregation: str = "max",
    ) -> BagSizeEffectReport:
        """Real experiment: measure the all-normal-bag false-positive rate at each bag size.

        ``all_normal_score_pools`` maps bag_size -> list of score arrays, one
        array per all-normal bag at that size. A max-aggregation rule is
        expected to produce a higher false-positive rate as bag size grows
        (more draws from the normal-score tail per bag) -- this method
        measures that directly rather than asserting it.
        """
        report = BagSizeEffectReport(aggregation=aggregation)
        for bag_size in sorted(all_normal_score_pools):
            bags = all_normal_score_pools[bag_size]
            if not bags:
                continue
            flags = [self.predict_bag(bag, aggregation=aggregation) for bag in bags]
            fp_rate = float(np.mean(flags))
            report.bag_sizes.append(bag_size)
            report.false_positive_rates.append(fp_rate)
        return report

    def evaluate_mixtures(
        self,
        mixture_suite: Dict[float, List[Dict[str, Any]]],
        score_fn: Callable[[Sequence[Dict[str, Any]]], np.ndarray],
        label_fn: Callable[[Sequence[Dict[str, Any]]], np.ndarray],
        aggregation: str = "max",
    ) -> Dict[float, Dict[str, float]]:
        """Evaluate real per-bag and pooled metrics across prevalence levels.

        ``mixture_suite`` is ``{prevalence: [bag, bag, ...]}`` where each
        ``bag`` is either a plain list of cell-record dicts, or a
        ``mem.anomaly.mixtures.MixtureBag`` (its ``.cells`` is used
        automatically). ``score_fn``/``label_fn`` are supplied by the caller
        so this evaluator never assumes how cell embeddings/ground-truth
        labels are extracted from a bag's cells.
        """
        results: Dict[float, Dict[str, float]] = {}
        for prevalence, bags in mixture_suite.items():
            all_scores: List[float] = []
            all_labels: List[int] = []
            bag_flags: List[bool] = []
            bag_has_rare_cells: List[bool] = []
            for raw_bag in bags:
                bag = raw_bag.cells if hasattr(raw_bag, "cells") else raw_bag
                scores = np.asarray(score_fn(bag), dtype=np.float64)
                labels = np.asarray(label_fn(bag), dtype=np.int64)
                all_scores.extend(scores.tolist())
                all_labels.extend(labels.tolist())
                flagged = self.predict_bag(scores, aggregation=aggregation)
                bag_flags.append(flagged)
                bag_has_rare_cells.append(bool(labels.sum() > 0))

            all_scores_arr = np.asarray(all_scores, dtype=np.float64)
            all_labels_arr = np.asarray(all_labels, dtype=np.int64)
            cell_metrics = self.evaluate(all_scores_arr, all_labels_arr) if all_scores_arr.size else {}

            n_bags = len(bags)
            rare_cell_bag_idx = [i for i, has_rare in enumerate(bag_has_rare_cells) if has_rare]
            bag_sensitivity = (
                sum(bag_flags[i] for i in rare_cell_bag_idx) / len(rare_cell_bag_idx)
                if rare_cell_bag_idx else float("nan")
            )
            all_normal_bag_idx = [i for i, has_rare in enumerate(bag_has_rare_cells) if not has_rare]
            all_normal_false_alert_rate = (
                sum(bag_flags[i] for i in all_normal_bag_idx) / len(all_normal_bag_idx)
                if all_normal_bag_idx else float("nan")
            )

            results[prevalence] = {
                **cell_metrics,
                "n_bags": n_bags,
                "bag_level_sensitivity": bag_sensitivity,
                "all_normal_bag_false_alert_rate": all_normal_false_alert_rate,
            }
        return results
