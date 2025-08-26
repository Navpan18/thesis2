from __future__ import annotations
import numpy as np


def specificity_from_confusion(tp: int, tn: int, fp: int, fn: int) -> float:
    """
    Specificity = TN / (TN + FP)
    """
    return tn / (tn + fp + 1e-9)


def specificity_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, thr: float
) -> float:
    y_pred = (y_score >= thr).astype(np.uint8)
    t = y_true.astype(np.uint8).ravel()
    p = y_pred.ravel()
    tn = int(((1 - p) & (1 - t)).sum())
    fp = int((p & (1 - t)).sum())
    return specificity_from_confusion(0, tn, fp, 0)
