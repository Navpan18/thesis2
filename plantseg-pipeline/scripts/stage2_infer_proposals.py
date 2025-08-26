from __future__ import annotations
import argparse, os, glob, json, csv
import numpy as np
import cv2
import torch
from tqdm import tqdm

from plantseg_core.utils import load_config
from plantseg_core.models.segmentor import Segmentor
from plantseg_core.infer.tiler import infer_sliding


def _resolve_stage1_ckpt(base_dir: str, run_sel: str, ckpt_tag: str) -> str:
    run_path = os.path.join(base_dir, "runs", run_sel)
    if os.path.islink(run_path) or run_sel.endswith(".symlink"):
        try:
            run_path = os.readlink(run_path)
        except OSError:
            with open(run_path, "r") as f:
                run_path = f.read().strip()
    ckpt = os.path.join(run_path, "checkpoints", ckpt_tag)
    if os.path.islink(ckpt) or ckpt.endswith(".symlink"):
        try:
            ckpt = os.readlink(ckpt)
        except OSError:
            with open(ckpt, "r") as f:
                ckpt = f.read().strip()
    if not ckpt.endswith(".pt"):
        ckpt += ""  # ensure final resolves to .pt file
    return (
        ckpt
        if os.path.exists(ckpt)
        else os.path.join(run_path, "checkpoints", "epoch_ep001_end.pt")
    )


def _collect_images(img_root: str):
    paths = []
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        paths += glob.glob(os.path.join(img_root, f"*{ext}"))
    return sorted(paths)


def _normalize(img_bgr, mean, std):
    x = img_bgr[..., ::-1].astype(np.float32) / 255.0  # to RGB
    x = (x - np.array(mean)[None, None, :]) / np.array(std)[None, None, :]
    x = np.transpose(x, (2, 0, 1))[None, ...]  # 1x3xHxW
    return torch.from_numpy(x)


def _components(bin_mask):
    num, lab = cv2.connectedComponents(bin_mask.astype(np.uint8), connectivity=8)
    return lab, num - 1


def _bbox_for_label(lab, k):
    ys, xs = np.where(lab == k)
    if ys.size == 0:
        return 0, 0, 0, 0
    return ys.min(), xs.min(), ys.max() + 1, xs.max() + 1


def _pad_crop(img, y0, x0, y1, x1, out_size):
    h, w = img.shape[:2]
    cy = (y0 + y1) // 2
    cx = (x0 + x1) // 2
    half = out_size // 2
    y0c = max(0, cy - half)
    y1c = min(h, cy + half)
    x0c = max(0, cx - half)
    x1c = min(w, cx + half)
    crop = img[y0c:y1c, x0c:x1c]
    if crop.shape[0] != out_size or crop.shape[1] != out_size:
        pad = ((0, out_size - crop.shape[0]), (0, out_size - crop.shape[1]), (0, 0))
        crop = np.pad(crop, pad, mode="reflect")
    return crop


def _iou_binary(a, b):
    inter = int((a & b).sum())
    if inter == 0:
        return 0.0
    return inter / (int(a.sum() + b.sum() - inter) + 1e-9)


def main(cfg_path: str, split: str):
    cfg = load_config(cfg_path)
    st2 = cfg["stage2"]
    dcfg = cfg["dataset"]

    # Load Stage-1 model
    ckpt = _resolve_stage1_ckpt(st2["from_stage1_dir"], st2["use_run"], st2["ckpt_tag"])
    device = "cuda:0"
    model = Segmentor(
        out_channels=1, attention_blocks=cfg["model"]["attention"].get("blocks", 2)
    ).to(device)
    sd = torch.load(ckpt, map_location=device)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)

    img_root = dcfg["images"][split]
    gt_root = dcfg["masks"][split]
    out_root = os.path.join(st2["export_root"], "runs")
    os.makedirs(out_root, exist_ok=True)
    # new run dir for proposals
    run_dir = os.path.join(out_root, f"props_{split}")
    os.makedirs(run_dir, exist_ok=True)
    props_dir = os.path.join(run_dir, st2["props_subdir"])
    os.makedirs(props_dir, exist_ok=True)
    crops_dir = os.path.join(props_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)

    # index CSV with columns: stem, comp_id, y0,x0,y1,x1, area, prob_mean, label(0/1)
    index_path = os.path.join(props_dir, "props_index.csv")
    writer = csv.writer(open(index_path, "w", newline=""))
    writer.writerow(
        ["stem", "comp_id", "y0", "x0", "y1", "x1", "area", "prob_mean", "label"]
    )

    low_thr = float(st2["low_threshold"])
    min_area = int(st2["min_component_area"])
    crop_sz = int(st2["crops_size"])
    iou_thr = float(st2["iou_label_thr"])

    mean, std = dcfg["mean"], dcfg["std"]
    tile = dcfg["tile_size"]
    stride = dcfg.get("stride", tile - 128)

    img_paths = _collect_images(img_root)
    for ip in tqdm(img_paths, desc=f"Proposals[{split}]"):
        stem = os.path.splitext(os.path.basename(ip))[0]
        gt_path = os.path.join(gt_root, stem + ".png")
        gt = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        if gt is None:
            continue
        gt_bin = gt[..., 0] if gt.ndim == 3 else gt
        gt_bin = (gt_bin > 0).astype(np.uint8)

        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        x = _normalize(img, mean, std).to(device)

        prob = infer_sliding(
            model,
            x,
            tile=tile,
            stride=stride,
            device=device,
            amp=True,
            channels_last=True,
        )
        pm = (prob >= low_thr).astype(np.uint8)

        lab, ncomp = _components(pm)
        if ncomp <= 0:
            continue

        for k in range(1, ncomp + 1):
            y0, x0, y1, x1 = _bbox_for_label(lab, k)
            comp = (lab == k).astype(np.uint8)
            area = int(comp.sum())
            if area < min_area:
                continue
            mean_p = float(prob[y0:y1, x0:x1].mean())

            # crop RGB
            crop_rgb = _pad_crop(img, y0, x0, y1, x1, crop_sz)
            cv2.imwrite(os.path.join(crops_dir, f"{stem}_k{k:03d}.png"), crop_rgb)

            # label via IoU with GT
            gt_comp = (gt_bin[y0:y1, x0:x1] > 0).astype(np.uint8)
            pr_comp = comp[y0:y1, x0:x1]
            iou = _iou_binary(gt_comp, pr_comp)
            label = int(iou >= iou_thr)

            writer.writerow([stem, k, y0, x0, y1, x1, area, mean_p, label])

    print(f"[OK] Proposals written to: {props_dir}")
    print(f"     Crops for verifier: {crops_dir}")
    print(f"     Index CSV: {index_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument(
        "--split", type=str, choices=["train", "val", "test"], required=True
    )
    args = ap.parse_args()
    main(args.config, args.split)
