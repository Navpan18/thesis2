from __future__ import annotations
import argparse, os, csv, random, json, socket
from datetime import datetime

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

from plantseg_core.utils import load_config, get_logger, set_seed
from plantseg_core.models.verifier import VerifierTinyCNN


class VerifierCropDataset(Dataset):
    def __init__(self, crops_dir: str, index_csv: str):
        self.samples = []
        with open(index_csv, "r") as f:
            r = csv.DictReader(f)
            for row in r:
                stem = row["stem"]
                k = int(row["comp_id"])
                path = os.path.join(crops_dir, f"{stem}_k{k:03d}.png")
                if not os.path.exists(path):
                    continue
                label = int(row["label"])
                self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # simple normalization to ImageNet
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img), torch.tensor([y], dtype=torch.float32)


def _mk_run_dir(base_out: str, tag="verifier") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname().split(".")[0]
    run_dir = os.path.join(base_out, "runs", f"{tag}_{ts}_{host}")
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    return run_dir


def main(cfg_path: str, props_root: str):
    cfg = load_config(cfg_path)
    st2 = cfg["stage2"]
    ver = cfg["verifier"]

    # props_root is typically: experiments/stage2_cascade/runs/props_val (or props_train)
    crops_dir = os.path.join(props_root, st2["props_subdir"], "crops")
    index_csv = os.path.join(props_root, st2["props_subdir"], "props_index.csv")
    ds = VerifierCropDataset(crops_dir, index_csv)
    if len(ds) == 0:
        raise RuntimeError(
            "No crops found to train verifier — run stage2_infer_proposals.py first."
        )

    set_seed(27)
    val_ratio = float(ver.get("val_split", 0.15))
    n_val = max(1, int(len(ds) * val_ratio))
    n_train = max(1, len(ds) - n_val)
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    bsz = int(ver["batch_size"])
    num_workers = 4
    train_loader = DataLoader(
        train_ds,
        batch_size=bsz,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bsz,
        shuffle=False,
        num_workers=max(1, num_workers // 2),
        pin_memory=True,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    amp = bool(ver.get("amp", True))
    channels_last = bool(ver.get("channels_last", True))

    model = VerifierTinyCNN().to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    opt = torch.optim.AdamW(
        model.parameters(), lr=ver["lr"], weight_decay=ver["weight_decay"]
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    bce = nn.BCEWithLogitsLoss()

    run_dir = _mk_run_dir(ver["out_dir"], tag="verifier")
    logger = get_logger(os.path.join(run_dir, "logs"), name="stage2_verifier")

    best_val = -1e9
    epochs = int(ver["epochs"])

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in tqdm(train_loader, desc=f"Verifier Train ep{ep}"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if channels_last:
                x = x.to(memory_format=torch.channels_last)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x).squeeze(1)
                loss = bce(logits, y.squeeze(1))

            opt.zero_grad(set_to_none=True)
            if amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            loss_sum += float(loss.detach().cpu())

        # val AUC-like proxy: accuracy at thr=0.5
        model.eval()
        tp = tn = fp = fn = 0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Verifier Val ep{ep}"):
                x = x.to(device)
                if channels_last:
                    x = x.to(memory_format=torch.channels_last)
                logits = model(x).squeeze(1)
                preds = (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()
                ys = (y.squeeze(1) >= 0.5).long().cpu().numpy()
                tp += int(((preds == 1) & (ys == 1)).sum())
                tn += int(((preds == 0) & (ys == 0)).sum())
                fp += int(((preds == 1) & (ys == 0)).sum())
                fn += int(((preds == 0) & (ys == 1)).sum())
        acc = (tp + tn) / max(1, tp + tn + fp + fn)
        logger.info(
            f"Epoch {ep}: train_loss={loss_sum/len(train_loader):.4f}, val_acc={acc:.4f}"
        )

        # save best
        if acc > best_val:
            best_val = acc
            ckpt_path = os.path.join(run_dir, "checkpoints", "verifier_best.pt")
            torch.save(
                {"state_dict": model.state_dict(), "val_acc": float(acc)}, ckpt_path
            )
            logger.info(f"Saved best verifier to {ckpt_path}")

    logger.info("Verifier training complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", type=str, required=True, help="configs/stage2_cascade.yaml"
    )
    ap.add_argument(
        "--props",
        type=str,
        required=True,
        help="Path to proposals run dir (e.g., experiments/stage2_cascade/runs/props_val)",
    )
    args = ap.parse_args()
    main(args.config, args.props)
