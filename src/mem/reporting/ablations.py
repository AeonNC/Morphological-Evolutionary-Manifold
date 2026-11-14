"""Ablation-study aggregation (Stage 9 fix).

``AblationStudy.run_all()`` previously returned a hardcoded table of
fabricated AUPRC numbers for GLA/TDA/SupCon, explicitly commented "MOCK:
Returns results for the smoke run." ``scripts/run_research_results.py``
consumed this as if it were a real finding. That is exactly the
contract's prohibited "manufacture experiments to fill tables" / fake
metric fallback. The mock has been removed outright: ``run_all`` now
requires real per-run results and raises rather than substituting
invented numbers when none are supplied.

Research Use Only — no ablation result in this module implies a
scientific or clinical conclusion; see the computed p-values' wide
confidence intervals on small synthetic samples as the honest caveat,
not as "proof" of an effect.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


class NoAblationDataError(RuntimeError):
    """Raised when no real per-run ablation results are available.

    There is no synthetic or mock fallback for this error: a caller
    hitting it must either supply real runs or document the ablation as
    NOT_STARTED, never report invented numbers.
    """


class AblationStudy:
    """Orchestrates ablation-result aggregation over REAL per-run results.

    This class does not run training itself. It aggregates a results
    table that some other component (a real trainer run, or — in this
    synthetic-only project state — a small CPU smoke run producing a
    real, if scientifically inconclusive, metric) has already produced.
    """

    def __init__(self, config_path: str = "configs/base.yaml") -> None:
        self.config_path = config_path

    def run_all(self, per_run_results: pd.DataFrame) -> List[Dict[str, Any]]:
        """Aggregate ablation comparisons from real per-run results.

        Args:
            per_run_results: one row per completed run, with at minimum
                the columns ``component``, ``metric_name``, ``metric_value``,
                and ``ablated`` (bool: True when the component was removed).

        Raises:
            NoAblationDataError: if ``per_run_results`` is empty or missing
                required columns. There is no mock fallback.
        """
        required_cols = {"component", "metric_name", "metric_value", "ablated"}
        if per_run_results is None or len(per_run_results) == 0:
            raise NoAblationDataError(
                "AblationStudy.run_all() requires real per-run results; "
                "none were supplied. Report this ablation as NOT_STARTED "
                "rather than inventing a result."
            )
        missing = required_cols - set(per_run_results.columns)
        if missing:
            raise NoAblationDataError(
                f"per_run_results missing required columns: {sorted(missing)}"
            )

        out: List[Dict[str, Any]] = []
        for (component, metric_name), group in per_run_results.groupby(
            ["component", "metric_name"]
        ):
            with_vals = group.loc[~group["ablated"], "metric_value"].to_numpy(dtype=float)
            without_vals = group.loc[group["ablated"], "metric_value"].to_numpy(dtype=float)
            entry: Dict[str, Any] = {
                "component": component,
                "metric": metric_name,
                "with_n": len(with_vals),
                "without_n": len(without_vals),
                "with_mean": float(np.mean(with_vals)) if len(with_vals) else None,
                "without_mean": float(np.mean(without_vals)) if len(without_vals) else None,
            }
            if len(with_vals) >= 2 and len(without_vals) >= 2:
                t_stat, p_value = stats.ttest_ind(with_vals, without_vals, equal_var=False)
                entry["t_stat"] = float(t_stat)
                entry["p_value"] = float(p_value)
            else:
                entry["t_stat"] = None
                entry["p_value"] = None
                entry["note"] = "Fewer than 2 runs per arm; no statistical test computed."
            if entry["with_mean"] is not None and entry["without_mean"] not in (None, 0):
                entry["improvement"] = entry["with_mean"] - entry["without_mean"]
            else:
                entry["improvement"] = None
            out.append(entry)
        return out


def run_ablation_study(results_df: pd.DataFrame, ablation_col: str, metric_col: str) -> pd.DataFrame:
    """Analyzes the impact of a specific component (e.g., GLA vs No-GLA)."""
    summary = results_df.groupby(ablation_col)[metric_col].agg(["mean", "std", "count"])
    return summary


def compute_relative_improvement(base_val: float, improved_val: float) -> float:
    """Calculates percentage improvement. Raises on a zero base rather than
    silently returning inf/nan."""
    if base_val == 0:
        raise ZeroDivisionError("compute_relative_improvement: base_val is 0")
    return ((improved_val - base_val) / base_val) * 100
