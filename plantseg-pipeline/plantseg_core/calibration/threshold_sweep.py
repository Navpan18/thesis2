from __future__ import annotations
import numpy as np
import os, glob, json
import cv2
from typing import Dict, Tuple, List
from plantseg_core.metrics.pixel_pr import pixel_confusion
from plantseg_core.metrics.lesion_fppi import lesion_detection_metrics, aggregate_fppi


def _read_prob(p: str) -> np.ndarray:
    arr = (
        np.load(p)
        if p.lower().endswith(".npy")
        else cv2.imread(p, cv2.IMREAD_UNCHANGED)
    )
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _read_gt(p: str) -> np.ndarray:
    g = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if g.ndim == 3:
        g = g[..., 0]
    return (g > 0).astype(np.uint8)


def sweep(
    prob_dir: str,
    gt_dir: str,
    n_thr: int = 129,
    min_area: int = 0,
    target_precision: float = 0.95,
    max_fppi: float = 1.0,
) -> Dict[str, float]:
    # collect files by stem
    def _collect(root):
        files = []
        for ext in (".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
            files += glob.glob(os.path.join(root, f"*{ext}"))
        out = {}
        for p in files:
            out[os.path.splitext(os.path.basename(p))[0]] = p
        return out

    P = _collect(prob_dir)
    G = _collect(gt_dir)
    common = sorted(set(P.keys()) & set(G.keys()))
    if not common:
        raise RuntimeError("No overlap between prob_dir and gt_dir.")

    thrs = np.linspace(0, 1, n_thr, dtype=np.float32)
    best = {"precision": 0.0, "recall": 0.0, "threshold": 0.5, "fppi": 1e9}

    for t in thrs:
        # accumulate pixel confusion + lesion counts
        agg = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        lesion_counts = []
        for stem in common:
            prob = _read_prob(P[stem])
            gt = _read_gt(G[stem])
            pred = (prob >= t).astype(np.uint8)
            # area opening if requested
            if min_area > 0:
                from plantseg_core.infer.postprocess import area_opening

                pred = area_opening(pred, min_area=min_area)

            c = pixel_confusion(gt, pred)
            for k in ["tp", "tn", "fp", "fn"]:
                agg[k] += int(c[k])
            lesion_counts.append(lesion_detection_metrics(pred, gt, iou_thr=0.2))
        tn, fp, fn, tp = agg["tn"], agg["fp"], agg["fn"], agg["tp"]
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        fppi = aggregate_fppi(lesion_counts)["FPPI"]

        # keep best threshold satisfying constraints
        if prec >= target_precision and fppi <= max_fppi:
            if prec > best["precision"] or (
                prec == best["precision"] and rec > best["recall"]
            ):
                best = {
                    "precision": float(prec),
                    "recall": float(rec),
                    "threshold": float(t),
                    "fppi": float(fppi),
                }

    return best
