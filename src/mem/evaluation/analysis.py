import numpy as np
import pandas as pd
from typing import List, Dict, Any

def identify_high_confidence_failures(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.9) -> pd.DataFrame:
    """
    Identifies "Dangerous" samples: those where the model is very confident but wrong.
    """
    confidences = np.max(y_probs, axis=1)
    predictions = np.argmax(y_probs, axis=1)

    # Mask for confident but wrong
    mask = (confidences >= threshold) & (predictions != y_true)

    failures = pd.DataFrame({
        "true_label": y_true[mask],
        "pred_label": predictions[mask],
        "confidence": confidences[mask]
    })

    return failures

def analyze_error_distribution(conf_matrix: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    """
    Analyzes the confusion matrix to find the most confused class pairs.
    """
    # Find the largest off-diagonal element
    off_diag = conf_matrix.copy()
    np.fill_diagonal(off_diag, 0)

    max_idx = np.unravel_index(np.argmax(off_diag), off_diag.shape)

    return {
        "most_confused_pair": (class_names[max_idx[0]], class_names[max_idx[1]]),
        "count": off_diag[max_idx]
    }
