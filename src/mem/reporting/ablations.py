import pandas as pd
from typing import List, Dict, Any

class AblationStudy:
    """
    Orchestrates ablation experiments.
    """
    def __init__(self, config_path: str = "configs/base.yaml"):
        self.config_path = config_path

    def run_all(self) -> List[Dict[str, Any]]:
        """
        Runs all pre-defined ablation studies.
        MOCK: Returns results for the smoke run.
        """
        return [
            {"component": "GLA", "metric": "AUPRC", "with": 0.82, "without": 0.71, "improvement": 0.11},
            {"component": "TDA", "metric": "AUPRC", "with": 0.82, "without": 0.75, "improvement": 0.07},
            {"component": "SupCon", "metric": "AUPRC", "with": 0.82, "without": 0.68, "improvement": 0.14},
        ]

def run_ablation_study(results_df: pd.DataFrame, ablation_col: str, metric_col: str) -> pd.DataFrame:

    """
    Analyzes the impact of a specific component (e.g., GLA vs No-GLA).
    """
    # Group by the ablation flag and compute mean/std
    summary = results_df.groupby(ablation_col)[metric_col].agg(['mean', 'std', 'count'])
    return summary

def compute_relative_improvement(base_val: float, improved_val: float) -> float:
    """
    Calculates percentage improvement.
    """
    return ((improved_val - base_val) / base_val) * 100
