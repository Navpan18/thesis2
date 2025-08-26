from __future__ import annotations
import argparse, os, glob, json
import numpy as np
import cv2
from typing import Dict, List, Tuple

from plantseg_core.utils import load_config
from plantseg_core.metrics.pixel_pr import pixel_confusion
from plantseg_core.metrics.curves import pr_curve, precision_at_fixed_recall
from plantseg_core.metrics.lesion_fppi import lesion_detection_metrics, aggregate_fppi
from plantseg_core.metrics.specificity import specificity_from_confusion

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy")


def _read_mask(path: str) -> np.ndarray:
    if path.lower().endswith(".npy"):
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr.astype(np.float32)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to read: {path}")
    if img.ndim == 3:
        img = img[..., 0]
    return img.astype(np.float32)


def _binarize(x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    if x.max() > 1.0:
        x = x / 255.0
    return (x >= 0.5).astype(np.uint8)


def _normalize_score(x: np.ndarray) -> np.ndarray:
    # Normalize to [0,1] if looks like 0..255, otherwise clip.
    if x.max() > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def _collect_by_stem(root: str) -> Dict[str, str]:
    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(root, f"*{ext}"))
    out = {}
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        out[stem] = p
    return out


def _gt_mask_paths(cfg: dict, split: str) -> Dict[str, str]:
    mask_root = cfg["dataset"]["masks"][split]
    return _collect_by_stem(mask_root)


def _pred_mask_paths(pred_dir: str) -> Dict[str, str]:
    return _collect_by_stem(pred_dir)


def main(
    cfg_path: str,
    split: str,
    pred_dir: str,
    out_dir: str | None,
    do_pr: bool,
    lesion_iou_thr: float,
):
    cfg = load_config(cfg_path)
    gt = _gt_mask_paths(cfg, split)
    prd = _pred_mask_paths(pred_dir)

    common = sorted(set(gt.keys()) & set(prd.keys()))
    if not common:
        # fallback: try sorted order if counts match (warn)
        gt_list = sorted(gt.values())
        pr_list = sorted(prd.values())
        if len(gt_list) != len(pr_list):
            raise RuntimeError(
                "No name overlap between preds and GT, and counts differ. Please align stems."
            )
        common = [f"idx{i:05d}" for i in range(len(gt_list))]
        gt = {k: v for k, v in zip(common, gt_list)}
        prd = {k: v for k, v in zip(common, pr_list)}
        print("[WARN] Using order-matched pairing (stems differ).")

    print(f"[INFO] Evaluating {len(common)} images for split='{split}'")

    # Prepare output directory
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(pred_dir.rstrip("/")), "reports")
    os.makedirs(out_dir, exist_ok=True)

    # Aggregates
    agg_conf = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    lesion_counts = []
    per_image_rows = []

    # For PR curve (optional), we accumulate flattened arrays (careful with RAM; limit size if huge)
    pr_enabled = bool(do_pr)
    y_trues_concat = []
    y_scores_concat = []

    for stem in common:
        gt_path = gt[stem]
        pr_path = prd[stem]
        gt_mask = _read_mask(gt_path)
        # ensure binary GT
        gt_bin = (gt_mask > 0.5).astype(np.uint8)

        pred_raw = _read_mask(pr_path)
        # if predictions are already binarized images (0/255), this will be identical
        score = _normalize_score(pred_raw)

        # Pixel confusion at default threshold=0.5
        pred_bin = (score >= 0.5).astype(np.uint8)
        c = pixel_confusion(gt_bin, pred_bin)
        for k in ["tp", "tn", "fp", "fn"]:
            agg_conf[k] += int(c[k])

        # Lesion-level metrics
        lesion_counts.append(
            lesion_detection_metrics(pred_bin, gt_bin, iou_thr=lesion_iou_thr)
        )

        # Optional PR accumulation (subsample if extremely large to avoid RAM blowup)
        if pr_enabled:
            if gt_bin.size > 8_000_000:  # ~8M px cap per image
                # random subsample 2M pixels
                idx = np.random.choice(gt_bin.size, size=2_000_000, replace=False)
                y_trues_concat.append(gt_bin.ravel()[idx])
                y_scores_concat.append(score.ravel()[idx])
            else:
                y_trues_concat.append(gt_bin.ravel())
                y_scores_concat.append(score.ravel())

        per_image_rows.append(
            {
                "stem": stem,
                "px_iou_fg": float(c["iou_fg"]),
                "px_miou": float(c["miou"]),
                "tp_lesion": int(lesion_counts[-1]["tp"]),
                "fp_lesion": int(lesion_counts[-1]["fp"]),
                "fn_lesion": int(lesion_counts[-1]["fn"]),
                "gt_lesions": int(lesion_counts[-1]["ngt"]),
                "pred_lesions": int(lesion_counts[-1]["npred"]),
            }
        )

    # Aggregate pixel metrics
    tn, fp, fn, tp = agg_conf["tn"], agg_conf["fp"], agg_conf["fn"], agg_conf["tp"]
    iou_fg = tp / (tp + fp + fn + 1e-9)
    iou_bg = tn / (tn + fp + fn + 1e-9)
    px_miou = (iou_fg + iou_bg) / 2.0
    px_acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    spec = specificity_from_confusion(tp, tn, fp, fn)

    # Lesion FPPI and lesion PR
    lesion_agg = aggregate_fppi(lesion_counts)

    # Optional PR curve (pixel-level)
    pr_summary = {}
    if pr_enabled:
        y_true = np.concatenate(y_trues_concat)
        y_score = np.concatenate(y_scores_concat).astype(np.float32)
        curve = pr_curve(y_true, y_score, n_thresh=256)
        pr50 = precision_at_fixed_recall(y_true, y_score, target_recall=0.50)
        pr60 = precision_at_fixed_recall(y_true, y_score, target_recall=0.60)

        # save curve arrays
        np.save(os.path.join(out_dir, f"pr_thresholds.npy"), curve["thresholds"])
        np.save(os.path.join(out_dir, f"pr_precision.npy"), curve["precision"])
        np.save(os.path.join(out_dir, f"pr_recall.npy"), curve["recall"])

        pr_summary = {
            "precision_at_recall_0.50": pr50,
            "precision_at_recall_0.60": pr60,
        }

    # Save per-image CSV
    try:
        import csv

        with open(
            os.path.join(out_dir, f"per_image_{split}.csv"), "w", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
            w.writeheader()
            w.writerows(per_image_rows)
    except Exception as e:
        print(f"[WARN] Failed writing CSV per-image: {e}")

    # Save summary JSON
    summary = {
        "split": split,
        "count_images": len(common),
        "pixel": {
            "miou": float(px_miou),
            "iou_fg": float(iou_fg),
            "iou_bg": float(iou_bg),
            "accuracy": float(px_acc),
            "specificity": float(spec),
            "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        },
        "lesion": lesion_agg,
        "pr_summary": pr_summary,
        "settings": {
            "lesion_iou_thr": float(lesion_iou_thr),
            "pred_dir": pred_dir,
        },
    }
    with open(os.path.join(out_dir, f"metrics_{split}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configs/data.yaml (or merged yaml).",
    )
    ap.add_argument(
        "--split", type=str, choices=["train", "val", "test"], required=True
    )
    ap.add_argument(
        "--pred",
        type=str,
        required=True,
        help="Directory with prediction images (png/jpg/tif/npy).",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Where to write reports (default: ../reports relative to pred).",
    )
    ap.add_argument(
        "--pr",
        action="store_true",
        help="Compute PR curve & Precision@Recall (slower, uses more RAM).",
    )
    ap.add_argument(
        "--lesion-iou",
        type=float,
        default=0.2,
        help="IoU threshold for lesion-level TP (default 0.2).",
    )
    args = ap.parse_args()
    main(args.config, args.split, args.pred, args.out, args.pr, args.lesion_iou)
