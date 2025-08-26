import numpy as np
from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, List

def precision_recall(y_true, y_prob, threshold=0.5):
    """
    Compute precision/recall for binary masks.
    y_true: [H,W] {0,1}, y_prob: [H,W] float.
    """
    y_pred = (y_prob >= threshold).astype(np.uint8)
    tp = (y_pred * y_true).sum()
    fp = (y_pred * (1 - y_true)).sum()
    fn = ((1 - y_pred) * y_true).sum()
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    return prec, rec


def precision_recall_from_scores(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute precision/recall arrays for many thresholds on binary masks.
    y_true: {0,1} array
    y_score: [0,1] or any monotonic score array
    thresholds: array of thresholds applied to y_score to call positives
    Returns: (precision[], recall[]) aligned with thresholds
    """
    t = y_true.astype(np.uint8).ravel()
    s = y_score.ravel()

    prec = np.zeros_like(thresholds, dtype=np.float64)
    rec = np.zeros_like(thresholds, dtype=np.float64)

    P = t.sum()
    for i, thr in enumerate(thresholds):
        p = (s >= thr).astype(np.uint8)
        tp = (p & t).sum()
        fp = (p & (1 - t)).sum()
        fn = ((1 - p) & t).sum()
        prec[i] = tp / (tp + fp + 1e-9)
        rec[i] = tp / (tp + fn + 1e-9)
    return prec, rec


def best_precision_at_recall(
    prec: np.ndarray, rec: np.ndarray, thresholds: np.ndarray, target_recall: float
) -> Dict[str, float]:
    """
    Among thresholds where recall >= target_recall, pick the one with max precision.
    Returns dict with precision, recall, threshold.
    """
    mask = rec >= target_recall
    if not np.any(mask):
        # fallback: closest recall above/below
        idx = int(np.argmax(rec))
        return {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "threshold": float(thresholds[idx]),
        }
    idxs = np.where(mask)[0]
    best_idx = idxs[int(np.argmax(prec[mask]))]
    return {
        "precision": float(prec[best_idx]),
        "recall": float(rec[best_idx]),
        "threshold": float(thresholds[best_idx]),
    }


def pixel_confusion(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> dict:
    """
    Basic pixel confusion + derivatives for binary masks.
    """
    t = y_true_bin.astype(np.uint8).ravel()
    p = y_pred_bin.astype(np.uint8).ravel()
    tp = int((p & t).sum())
    tn = int(((1 - p) & (1 - t)).sum())
    fp = int((p & (1 - t)).sum())
    fn = int(((1 - p) & t).sum())
    iou_fg = tp / (tp + fp + fn + 1e-9)
    iou_bg = tn / (tn + fp + fn + 1e-9)
    miou = (iou_fg + iou_bg) / 2.0
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "iou_fg": iou_fg,
        "iou_bg": iou_bg,
        "miou": miou,
        "acc": acc,
    }
