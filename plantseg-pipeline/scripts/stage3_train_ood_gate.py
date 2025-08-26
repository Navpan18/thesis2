from __future__ import annotations
import argparse, os, glob, json, numpy as np, cv2, torch
from plantseg_core.utils import load_config
from plantseg_core.models.segmentor import Segmentor
from plantseg_core.models.ood_gate import energy_score_from_logits
from plantseg_core.metrics.lesion_fppi import lesion_detection_metrics, aggregate_fppi


def _resolve_symlink(p: str) -> str:
    if os.path.islink(p) or p.endswith(".symlink"):
        try:
            return os.readlink(p)
        except OSError:
            with open(p, "r") as f:
                return f.read().strip()
    return p


def _collect(root: str):
    files = []
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        files += glob.glob(os.path.join(root, f"*{ext}"))
    d = {}
    for p in files:
        d[os.path.splitext(os.path.basename(p))[0]] = p
    return d


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    st3 = cfg["stage3"]
    dcfg = cfg["dataset"]

    # model for logits/energy
    ckpt = _resolve_symlink(
        os.path.join(
            st3["from_stage1_dir"],
            "runs",
            st3["use_run"],
            "checkpoints",
            st3["ckpt_tag"],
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

    # refined masks to gate
    refined_dir = os.path.join(
        st3["refined_root"], st3["refined_run"], st3["refined_subdir"]
    )
    imgs = _collect(dcfg["images"]["val"])
    gts = _collect(dcfg["masks"]["val"])
    preds = _collect(refined_dir)
    stems = sorted(set(imgs.keys()) & set(gts.keys()) & set(preds.keys()))
    os.makedirs(os.path.join(st3["export_root"], "runs", "gated_val"), exist_ok=True)

    # compute baseline lesion metrics before gating
    base_counts = []
    for s in stems:
        gt = (cv2.imread(gts[s], cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
        pr = (cv2.imread(preds[s], cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
        base_counts.append(lesion_detection_metrics(pr, gt, iou_thr=0.2))
    base = aggregate_fppi(base_counts)

    # sweep energy thresholds
    taus = np.linspace(
        st3["energy_sweep"]["min_tau"],
        st3["energy_sweep"]["max_tau"],
        st3["energy_sweep"]["steps"],
    )
    best = {"tau": taus[0], "FPPI": 1e9, "drop_recall": 1.0}

    for tau in taus:
        counts = []
        for s in stems:
            img = cv2.imread(imgs[s], cv2.IMREAD_COLOR)
            x = img[..., ::-1].astype(np.float32) / 255.0
            mean = np.array(dcfg["mean"], np.float32)
            std = np.array(dcfg["std"], np.float32)
            x = ((x - mean) / std).transpose(2, 0, 1)[None, ...]
            xt = torch.from_numpy(x).to(device)
            with torch.no_grad():
                logits = model(xt)
                energy = (
                    energy_score_from_logits(logits)
                    .squeeze(0)
                    .squeeze(0)
                    .detach()
                    .cpu()
                    .numpy()
                )  # HxW

            pr = (cv2.imread(preds[s], cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
            # gate: remove components whose median energy > tau
            lab = cv2.connectedComponents(pr, connectivity=8)[1]
            out = np.zeros_like(pr, dtype=np.uint8)
            for k in range(1, lab.max() + 1):
                comp = lab == k
                medE = float(np.median(energy[comp]))
                if medE <= tau:  # keep only confident (low energy)
                    out[comp] = 1
            gt = (cv2.imread(gts[s], cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
            counts.append(lesion_detection_metrics(out, gt, iou_thr=0.2))

        agg = aggregate_fppi(counts)
        drop = max(0.0, base["lesion_recall"] - agg["lesion_recall"])
        if (
            drop <= st3["energy_sweep"]["min_recall_drop"]
            and agg["FPPI"] < best["FPPI"]
        ):
            best = {
                "tau": float(tau),
                "FPPI": float(agg["FPPI"]),
                "drop_recall": float(drop),
            }

    # save best gate and also produce gated masks
    gate_dir = os.path.join(st3["export_root"], "runs", "gated_val")
    os.makedirs(gate_dir, exist_ok=True)
    with open(os.path.join(st3["export_root"], "gate_config.json"), "w") as f:
        json.dump(best, f, indent=2)

    for s in stems:
        img = cv2.imread(imgs[s], cv2.IMREAD_COLOR)
        x = img[..., ::-1].astype(np.float32) / 255.0
        mean = np.array(dcfg["mean"], np.float32)
        std = np.array(dcfg["std"], np.float32)
        x = ((x - mean) / std).transpose(2, 0, 1)[None, ...]
        xt = torch.from_numpy(x).to(device)
        with torch.no_grad():
            logits = model(xt)
            energy = (
                energy_score_from_logits(logits)
                .squeeze(0)
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
            )
        pr = (cv2.imread(preds[s], cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
        lab = cv2.connectedComponents(pr, connectivity=8)[1]
        out = np.zeros_like(pr, dtype=np.uint8)
        for k in range(1, lab.max() + 1):
            comp = lab == k
            medE = float(np.median(energy[comp]))
            if medE <= best["tau"]:
                out[comp] = 1
        cv2.imwrite(os.path.join(gate_dir, f"{s}.png"), (out * 255).astype(np.uint8))

    print("[OK] OOD gating finished. Config:", best, " Gated masks:", gate_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    main(args.config)
