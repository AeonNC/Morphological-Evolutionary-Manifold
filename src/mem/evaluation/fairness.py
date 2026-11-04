import numpy as np
import pandas as pd
from typing import List, Dict, Any

def analyze_disparity(metrics_df: pd.DataFrame, group_col: str, metric_col: str) -> Dict[str, Any]:
    """
    Analyzes performance disparity across a specific group (e.g., scanner type).
    """
    group_stats = metrics_df.groupby(group_col)[metric_col].agg(['mean', 'std', 'count'])

    # Calculate max disparity
    max_val = group_stats[metric_col]['mean'].max()
    min_val = group_stats[metric_col]['mean'].min()
    disparity = max_val - min_val

    return {
        "group_stats": group_stats.to_dict(),
        "max_disparity": disparity,
        "is_biased": disparity > 0.1 # Threshold for significant bias
    }
