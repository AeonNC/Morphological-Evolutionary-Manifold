"""Bootstrap-CI aggregation (Stage 9 fix: patient/group-aware resampling).

The original ``bootstrap_metric`` resampled flat sample indices only,
which is exactly the contract's named risk: "no image-level bootstrap
pretending to be patient-level certainty." When many samples come from
the same patient/slide, flat-index resampling understates the true
variance, because it treats correlated samples as if they were
independent draws. ``bootstrap_metric`` now accepts an optional
``group_ids`` array; when given, it resamples whole groups, not
individual samples, and the result dict records which unit of
independence was actually used so a caller cannot mistake one for the
other.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


class MetricAggregator:
    """Aggregates final results with bootstrap confidence intervals."""

    def __init__(self, predictions: np.ndarray, targets: np.ndarray):
        self.predictions = np.asarray(predictions)
        self.targets = np.asarray(targets)

    def bootstrap_metric(
        self,
        metric_fn: Callable[[np.ndarray, np.ndarray], float],
        n_bootstraps: int = 1000,
        group_ids: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Tuple[float, Tuple[float, float], str]:
        """Computes a metric and its 95% CI via bootstrapping.

        Args:
            group_ids: optional array, same length as ``targets``, giving
                the patient/slide/sample ID each row belongs to. When
                provided, whole groups are resampled together (the unit
                of independence is the group); when omitted, individual
                rows are resampled (the unit of independence is the row,
                and the caller is explicitly told so via the returned
                ``unit_of_independence`` string — this is the
                image/row-level CI the contract warns is NOT a
                patient-level certainty).

        Returns:
            (mean, (ci_low, ci_high), unit_of_independence)
        """
        rng = np.random.default_rng(seed)
        stats_list = []
        n_samples = len(self.targets)

        if group_ids is None:
            for _ in range(n_bootstraps):
                indices = rng.choice(n_samples, size=n_samples, replace=True)
                stats_list.append(
                    metric_fn(self.targets[indices], self.predictions[indices])
                )
            unit = "row"
        else:
            group_ids = np.asarray(group_ids)
            if len(group_ids) != n_samples:
                raise ValueError("group_ids must be the same length as targets")
            unique_groups = np.unique(group_ids)
            n_groups = len(unique_groups)
            for _ in range(n_bootstraps):
                sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
                row_indices = np.concatenate(
                    [np.flatnonzero(group_ids == g) for g in sampled_groups]
                )
                stats_list.append(
                    metric_fn(self.targets[row_indices], self.predictions[row_indices])
                )
            unit = "group"

        mean_val = float(np.mean(stats_list))
        ci_low, ci_high = np.percentile(stats_list, [2.5, 97.5])
        return mean_val, (float(ci_low), float(ci_high)), unit

    def compute_final_report(
        self, metric_fns: Dict[str, Any], group_ids: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Generates the final statistics table, labeled with the actual
        unit of independence used for each metric's CI."""
        report = {}
        for name, fn in metric_fns.items():
            val, ci, unit = self.bootstrap_metric(fn, group_ids=group_ids)
            report[name] = {
                "mean": val,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "unit_of_independence": unit,
            }
        return report


def paired_bootstrap_difference(
    metric_a: np.ndarray,
    metric_b: np.ndarray,
    group_ids: Optional[np.ndarray] = None,
    n_bootstraps: int = 1000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Paired comparison of two methods' per-record metric arrays on the
    SAME records (contract: "paired comparisons on common test records").

    Args:
        metric_a, metric_b: per-record metric values for method A and
            method B, same length, same record order.
        group_ids: optional patient/slide IDs for group-aware resampling
            (see ``MetricAggregator.bootstrap_metric``).
    """
    metric_a = np.asarray(metric_a, dtype=float)
    metric_b = np.asarray(metric_b, dtype=float)
    if metric_a.shape != metric_b.shape:
        raise ValueError("metric_a and metric_b must be paired (same shape)")

    diff = metric_a - metric_b
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = []

    if group_ids is None:
        for _ in range(n_bootstraps):
            idx = rng.choice(n, size=n, replace=True)
            boot_means.append(float(np.mean(diff[idx])))
        unit = "row"
    else:
        group_ids = np.asarray(group_ids)
        unique_groups = np.unique(group_ids)
        for _ in range(n_bootstraps):
            sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([np.flatnonzero(group_ids == g) for g in sampled_groups])
            boot_means.append(float(np.mean(diff[idx])))
        unit = "group"

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": float(np.mean(diff)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "unit_of_independence": unit,
        "n_records": n,
    }
