from __future__ import annotations
import argparse, os, socket
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from plantseg_core.utils import load_config, get_logger, set_seed
from plantseg_core.dataio.dataset import TileDataset
from plantseg_core.models.segmentor import Segmentor
from plantseg_core.train.optimizers import build_optimizer


def _mk_run_dir(base_out: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname().split(".")[0]
    run_dir = os.path.join(base_out, "runs", f"run_{ts}_{host}")
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    return run_dir


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    s7 = cfg["stage7"]
    d = cfg["dataset"]

    set_seed(27)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Note: dataset returns mask as float [1,H,W]; we cast to long class indices.
    train_ds = TileDataset(
        d["images"]["train"],
        d["masks"]["train"],
        mean=d["mean"],
        std=d["std"],
        tile=d["tile_size"],
        tile_jitter=32,
        max_tiles_per_image=d.get("max_tiles_per_image", 24),
        pos_tile_prob=d.get("pos_tile_prob", 0.8),
        binary=False,
        augment=True,
    )
    val_ds = TileDataset(
        d["images"]["val"],
        d["masks"]["val"],
        mean=d["mean"],
        std=d["std"],
        tile=d["tile_size"],
        tile_jitter=0,
        max_tiles_per_image=1,
        pos_tile_prob=0.0,
        binary=False,
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=s7["batch_size"],
        shuffle=True,
        num_workers=d.get("num_workers", 6),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, d.get("num_workers", 6) // 2),
        pin_memory=True,
    )

    model = Segmentor(out_channels=s7["num_classes"], attention_blocks=2).to(device)
    if s7.get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    amp = bool(s7.get("amp", True))

    opt = build_optimizer(model, lr=s7["lr"], weight_decay=s7["weight_decay"])
    ce = nn.CrossEntropyLoss()  # consider class weights via Stage-0 extension

    run_dir = _mk_run_dir(s7["out_dir"])
    logger = get_logger(os.path.join(run_dir, "logs"), name="stage7")

    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    for ep in range(1, s7["epochs"] + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            # y: [N,1,H,W] float → long indices
            y = y.squeeze(1).long().to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)  # [N,C,H,W]
                loss = ce(logits, y)
            opt.zero_grad(set_to_none=True)
            if amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

        # quick val IoU (foreground merged)
        logger.info(f"Epoch {ep}: train_loss={float(loss.detach().cpu()):.4f}")

    torch.save(
        {"state_dict": model.state_dict()},
        os.path.join(run_dir, "checkpoints", "multiclass_last.pt"),
    )
    logger.info("Stage-7 training complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    main(args.config)
