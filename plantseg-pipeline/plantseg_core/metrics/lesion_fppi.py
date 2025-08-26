from __future__ import annotations
import numpy as np
import cv2
from typing import Tuple, Dict


def _components(mask_bin: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Connected components on a binary mask. Returns labels image and count (excluding background).
    """
    lab = cv2.connectedComponents(mask_bin.astype(np.uint8), connectivity=8)[1]
    num = lab.max()
    return lab, num


def _bbox_for_label(lab: np.ndarray, k: int) -> Tuple[int, int, int, int]:
    ys, xs = np.where(lab == k)
    if ys.size == 0:
        return 0, 0, 0, 0
    return ys.min(), xs.min(), ys.max() + 1, xs.max() + 1


def _iou_of_labels(lab_pred: np.ndarray, lab_gt: np.ndarray, kp: int, kg: int) -> float:
    p = (lab_pred == kp).astype(np.uint8)
    g = (lab_gt == kg).astype(np.uint8)
    inter = int((p & g).sum())
    if inter == 0:
        return 0.0
    union = int(p.sum() + g.sum() - inter)
    return inter / (union + 1e-9)


def lesion_detection_metrics(
    pred_bin: np.ndarray, gt_bin: np.ndarray, iou_thr: float = 0.2
) -> Dict[str, int | float]:
    """
    Compute lesion-level detection counts for a single image.
    A predicted component is a TP if it matches ANY GT component with IoU >= iou_thr.
    Others are FPs. GT components not matched are FNs (for lesion recall).
    """
    lab_p, npred = _components(pred_bin)
    lab_g, ngt = _components(gt_bin)

    if npred == 0 and ngt == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "npred": 0, "ngt": 0}

    # Build a matching matrix quickly by checking bbox overlaps first
    matched_g = set()
    tp = 0
    for kp in range(1, npred + 1):
        y0p, x0p, y1p, x1p = _bbox_for_label(lab_p, kp)
        best_iou = 0.0
        best_g = -1
        # restrict GT candidates by rough bbox overlap to save time
        for kg in range(1, ngt + 1):
            y0g, x0g, y1g, x1g = _bbox_for_label(lab_g, kg)
            if (x1p <= x0g) or (x1g <= x0p) or (y1p <= y0g) or (y1g <= y0p):
                continue  # no overlap
            iou = _iou_of_labels(lab_p, lab_g, kp, kg)
            if iou > best_iou:
                best_iou, best_g = iou, kg
        if best_iou >= iou_thr:
            tp += 1
            matched_g.add(best_g)

    fp = npred - tp
    fn = ngt - len(matched_g)
    return {"tp": tp, "fp": fp, "fn": fn, "npred": npred, "ngt": ngt}


def aggregate_fppi(all_counts: list) -> Dict[str, float]:
    """
    Given list of per-image dicts from lesion_detection_metrics, compute FPPI and lesion recall/precision.
    """
    TP = sum(d["tp"] for d in all_counts)
    FP = sum(d["fp"] for d in all_counts)
    FN = sum(d["fn"] for d in all_counts)
    N = len(all_counts)
    prec = TP / (TP + FP + 1e-9)
    rec = TP / (TP + FN + 1e-9)
    fppi = FP / max(1, N)
    return {
        "lesion_precision": prec,
        "lesion_recall": rec,
        "FPPI": fppi,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "N": N,
    }
