import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from scipy import stats

class MetricAggregator:
    """
    Aggregates final results with bootstrap confidence intervals.
    """
    def __init__(self, predictions: np.ndarray, targets: np.ndarray):
        self.predictions = predictions
        self.targets = targets

    def bootstrap_metric(self, metric_fn, n_bootstraps: int = 1000) -> Tuple[float, Tuple[float, float]]:
        """
        Computes a metric and its 95% confidence interval via bootstrapping.
        """
        stats_list = []
        n_samples = len(self.targets)

        for _ in range(n_bootstraps):
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            resampled_pred = self.predictions[indices]
            resampled_true = self.targets[indices]
            stats_list.append(metric_fn(resampled_true, resampled_pred))

        mean_val = np.mean(stats_list)
        ci_low, ci_high = np.percentile(stats_list, [2.5, 97.5])

        return mean_val, (ci_low, ci_high)

    def compute_final_report(self, metric_fns: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates the final statistics table.
        """
        report = {}
        for name, fn in metric_fns.items():
            val, ci = self.bootstrap_metric(fn)
            report[name] = {"mean": val, "ci_low": ci[0], "ci_high": ci[1]}
        return report
