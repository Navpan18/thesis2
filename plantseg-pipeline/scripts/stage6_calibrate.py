from __future__ import annotations
import argparse, os, glob, json, numpy as np, cv2, torch
from plantseg_core.utils import load_config
from plantseg_core.models.segmentor import Segmentor
from plantseg_core.infer.tiler import infer_sliding
from plantseg_core.calibration.threshold_sweep import sweep as sweep_thresholds


def _resolve_symlink(p: str) -> str:
    import os

    if os.path.islink(p) or p.endswith(".symlink"):
        try:
            return os.readlink(p)
        except OSError:
            with open(p, "r") as f:
                return f.read().strip()
    return p


def _collect(root: str):
    import glob, os

    files = []
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        files += glob.glob(os.path.join(root, f"*{ext}"))
    return sorted(files)


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    st6 = cfg["stage6"]
    d = cfg["dataset"]

    # prepare prob cache
    prob_dir = st6["prob_cache"]
    os.makedirs(prob_dir, exist_ok=True)

    # load model
    ckpt = _resolve_symlink(
        os.path.join(
            st6["from_stage1_dir"],
            "runs",
            st6["use_run"],
            "checkpoints",
            st6["ckpt_tag"],
        )
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = (
        Segmentor(
            out_channels=1, attention_blocks=cfg["model"]["attention"].get("blocks", 2)
        )
        .to(device)
        .eval()
    )
    sd = torch.load(ckpt, map_location=device)
    sd = sd.get("state_dict", sd)
    model.load_state_dict(sd, strict=False)

    img_root = d["images"][st6["split"]]
    gt_root = d["masks"][st6["split"]]
    mean, std = d["mean"], d["std"]
    tile = d["tile_size"]
    stride = d.get("stride", tile - 128)

    # compute/save probability maps (if not in cache)
    def normalize(img):
        x = img[..., ::-1].astype(np.float32) / 255.0
        x = (x - np.array(mean)[None, None, :]) / np.array(std)[None, None, :]
        return torch.from_numpy(np.transpose(x, (2, 0, 1))[None, ...])

    for ip in _collect(img_root):
        stem = os.path.splitext(os.path.basename(ip))[0]
        outp = os.path.join(prob_dir, f"{stem}.npy")
        if os.path.exists(outp):
            continue
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        x = normalize(img).to(device)
        prob = infer_sliding(
            model,
            x,
            tile=tile,
            stride=stride,
            device=device,
            amp=True,
            channels_last=True,
        )
        np.save(outp, prob.astype(np.float32))

    # sweep thresholds to meet precision & FPPI targets
    best = sweep_thresholds(
        prob_dir,
        gt_root,
        n_thr=st6["sweep"]["thresholds"],
        min_area=st6["sweep"]["min_area"],
        target_precision=st6["target_precision"],
        max_fppi=st6["max_fppi"],
    )

    # save operating point
    os.makedirs(st6["export_root"], exist_ok=True)
    with open(os.path.join(st6["export_root"], "operating_point.json"), "w") as f:
        json.dump(best, f, indent=2)
    print("[OK] Operating point:", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    main(args.config)
