from __future__ import annotations
import numpy as np
from typing import Dict
from .pixel_pr import precision_recall_from_scores, best_precision_at_recall


def pr_curve(
    y_true: np.ndarray, y_score: np.ndarray, n_thresh: int = 256
) -> Dict[str, np.ndarray]:
    """
    Build a PR curve. y_score assumed normalized to [0,1] (we will clip).
    Returns dict with 'thresholds', 'precision', 'recall'.
    """
    y = y_true.astype(np.uint8)
    s = np.clip(y_score.astype(np.float32), 0.0, 1.0)
    thresholds = np.linspace(0.0, 1.0, num=n_thresh, dtype=np.float32)
    prec, rec = precision_recall_from_scores(y, s, thresholds)
    return {"thresholds": thresholds, "precision": prec, "recall": rec}


def precision_at_fixed_recall(
    y_true: np.ndarray, y_score: np.ndarray, target_recall: float
) -> Dict[str, float]:
    curve = pr_curve(y_true, y_score)
    out = best_precision_at_recall(
        curve["precision"], curve["recall"], curve["thresholds"], target_recall
    )
    return out
