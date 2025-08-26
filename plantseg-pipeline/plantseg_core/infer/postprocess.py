from __future__ import annotations
import numpy as np
import cv2
import os
from typing import Optional


def area_opening(mask: np.ndarray, min_area: int) -> np.ndarray:
    lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]
    out = np.zeros_like(mask, dtype=np.uint8)
    for k in range(1, lab.max() + 1):
        comp = lab == k
        if int(comp.sum()) >= min_area:
            out[comp] = 1
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    # OpenCV floodfill trick for hole filling
    h, w = mask.shape
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = pad.copy().astype(np.uint8)
    cv2.floodFill(flood, None, (0, 0), 255)
    flood = flood[1:-1, 1:-1]
    holes = (flood == 0).astype(np.uint8) & (mask == 0)
    return (mask | holes).astype(np.uint8)


def smooth_contours(mask: np.ndarray, k: int = 3) -> np.ndarray:
    if k <= 1:
        return mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=1
    )
    return closed


def refine_mask(
    mask: np.ndarray,
    min_area: int = 0,
    close_kernel: int = 1,
    do_hole_fill: bool = True,
) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    if min_area > 0:
        m = area_opening(m, min_area=min_area)
    if do_hole_fill:
        m = fill_holes(m)
    if close_kernel > 1:
        m = smooth_contours(m, k=close_kernel)
    return m


def refine_dir(
    input_dir: str, output_dir: str, min_area: int, close_kernel: int, hole_fill: bool
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    import glob

    files = []
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"):
        files += glob.glob(os.path.join(input_dir, f"*{ext}"))
    for p in files:
        if p.lower().endswith(".npy"):
            m = np.load(p).astype(np.float32)
            if m.max() > 1.0:
                m = m / 255.0
            m = (m >= 0.5).astype(np.uint8)
            out = refine_mask(m, min_area, close_kernel, hole_fill)
            np.save(os.path.join(output_dir, os.path.basename(p)), out.astype(np.uint8))
        else:
            m = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if m.ndim == 3:
                m = m[..., 0]
            out = refine_mask(
                (m > 0).astype(np.uint8), min_area, close_kernel, hole_fill
            )
            cv2.imwrite(
                os.path.join(output_dir, os.path.basename(p)),
                (out * 255).astype(np.uint8),
            )
