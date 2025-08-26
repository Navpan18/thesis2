from __future__ import annotations
import os, glob, cv2, numpy as np
from typing import List, Tuple


def build_lesion_bank(
    img_dir: str,
    mask_dir: str,
    bank_dir: str,
    min_area: int = 12,
    patch_size: int = 96,
    max_per_image: int = 20,
):
    os.makedirs(bank_dir, exist_ok=True)
    imgs = sorted(
        sum(
            [
                glob.glob(os.path.join(img_dir, f"*{e}"))
                for e in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
            ],
            [],
        )
    )
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(mask_dir, stem + ".png")
        if not os.path.exists(mp):
            continue
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        msk = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if msk.ndim == 3:
            msk = msk[..., 0]
        binm = (msk > 0).astype(np.uint8)
        lab = cv2.connectedComponents(binm, connectivity=8)[1]
        picked = 0
        for k in range(1, lab.max() + 1):
            comp = (lab == k).astype(np.uint8)
            area = int(comp.sum())
            if area < min_area:
                continue
            ys, xs = np.where(comp)
            y0, y1 = ys.min(), ys.max() + 1
            x0, x1 = xs.min(), xs.max() + 1
            # center crop around component within patch_size
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            half = patch_size // 2
            y0c, y1c = max(0, cy - half), min(img.shape[0], cy + half)
            x0c, x1c = max(0, cx - half), min(img.shape[1], cx + half)
            crop = img[y0c:y1c, x0c:x1c]
            mask = comp[y0c:y1c, x0c:x1c]
            if crop.shape[0] != patch_size or crop.shape[1] != patch_size:
                pad = (
                    (0, patch_size - crop.shape[0]),
                    (0, patch_size - crop.shape[1]),
                    (0, 0),
                )
                crop = np.pad(crop, pad, mode="reflect")
                mask = np.pad(
                    mask,
                    ((0, patch_size - mask.shape[0]), (0, patch_size - mask.shape[1])),
                    mode="constant",
                )
            # save RGBA (alpha=mask)
            rgba = np.dstack([crop, (mask * 255).astype(np.uint8)])
            cv2.imwrite(os.path.join(bank_dir, f"{stem}_k{k:03d}.png"), rgba)
            picked += 1
            if picked >= max_per_image:
                break


def poisson_blend(
    base: np.ndarray, patch_rgba: np.ndarray, center: Tuple[int, int]
) -> np.ndarray:
    # OpenCV seamlessClone for Poisson blending; mask must be 3-channel or 1-channel
    mask = patch_rgba[..., 3]
    patch_rgb = patch_rgba[..., :3]
    y, x = center
    return cv2.seamlessClone(patch_rgb, base, mask, (x, y), cv2.NORMAL_CLONE)
