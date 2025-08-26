from __future__ import annotations
import argparse, os, time, json, socket
from datetime import datetime

import torch

from plantseg_core.utils import load_config, get_logger, set_seed, append_history
from plantseg_core.dataio.dataset import TileDataset
from plantseg_core.models.segmentor import Segmentor
from plantseg_core.train.engine import (
    build_dataloader,
    build_losses,
    build_optimizer,
    build_onecycle,
    train_one_epoch,
    validate,
    finalize_epoch,
    _rng_pack,
    _rng_unpack,
)
from plantseg_core.train.curriculum import PosTileProbScheduler


def _mk_run_dir(base_out: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname().split(".")[0]
    run_dir = os.path.join(base_out, "runs", f"run_{ts}_{host}")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "artifacts", "val_samples"), exist_ok=True)
    os.makedirs(os.path.join(base_out, "runs"), exist_ok=True)
    # latest symlink at stage folder
    latest_link = os.path.join(base_out, "runs", "latest.symlink")
    try:
        if os.path.islink(latest_link) or os.path.exists(latest_link):
            os.remove(latest_link)
        os.symlink(run_dir, latest_link)
    except Exception:
        with open(latest_link, "w") as f:
            f.write(run_dir)
    return run_dir


def main(cfg_path: str, dry_run: bool = False, resume_manifest: str | None = None):
    cfg = load_config(cfg_path)
    out_dir = cfg["experiment"]["out_dir"]
    run_dir = _mk_run_dir(out_dir)
    logger = get_logger(os.path.join(run_dir, "logs"), name="stage1")

    # save cfg snapshot
    cfg_snap = os.path.join(run_dir, "cfg_snapshot")
    os.makedirs(cfg_snap, exist_ok=True)
    import shutil

    shutil.copy2(cfg_path, os.path.join(cfg_snap, os.path.basename(cfg_path)))
    base_inc = cfg.get("include")
    if base_inc:
        shutil.copy2(base_inc, os.path.join(cfg_snap, os.path.basename(base_inc)))

    # seeds
    set_seed(cfg["train"]["seed"])

    device = cfg["train"]["device"]
    amp = bool(cfg["train"].get("amp", True))
    channels_last = bool(cfg["train"].get("channels_last", True))
    batch_size = int(cfg["train"]["batch_size"])
    epochs = int(cfg["train"]["epochs"])
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    freeze_encoder_epochs = int(cfg["train"].get("freeze_encoder_epochs", 0))
    log_every = int(cfg["experiment"].get("log_every", 50))

    # datasets
    dcfg = cfg["dataset"]
    train_ds = TileDataset(
        dcfg["images"]["train"],
        dcfg["masks"]["train"],
        mean=dcfg["mean"],
        std=dcfg["std"],
        tile=dcfg["tile_size"],
        tile_jitter=dcfg.get("tile_jitter", 32),
        max_tiles_per_image=dcfg.get("max_tiles_per_image", 24),
        pos_tile_prob=dcfg.get("pos_tile_prob", 0.8),
        binary=True,
        augment=True,
    )
    val_ds = TileDataset(
        dcfg["images"]["val"],
        dcfg["masks"]["val"],
        mean=dcfg["mean"],
        std=dcfg["std"],
        tile=dcfg["tile_size"],
        tile_jitter=0,
        max_tiles_per_image=1,
        pos_tile_prob=0.0,
        binary=True,
        augment=False,
    )

    train_loader, train_sampler = build_dataloader(
        train_ds,
        batch_size=batch_size,
        num_workers=dcfg.get("num_workers", 6),
        shuffle=True,
    )
    val_loader, _ = build_dataloader(
        val_ds,
        batch_size=1,
        num_workers=max(1, dcfg.get("num_workers", 6) // 2),
        shuffle=False,
    )

    # model
    model = Segmentor(
        out_channels=cfg["model"].get("out_channels", 1),
        attention_blocks=cfg["model"]["attention"].get("blocks", 2),
    ).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    # optimizer & scheduler
    opt = build_optimizer(
        model, lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"]
    )
    total_steps = epochs * len(train_loader)
    sched = None
    if cfg["optim"]["onecycle"]["enable"]:
        sched = build_onecycle(
            opt,
            max_lr=cfg["optim"]["lr"],
            total_steps=total_steps,
            pct_start=cfg["optim"]["onecycle"]["pct_start"],
            div_factor=cfg["optim"]["onecycle"]["div_factor"],
            final_div_factor=cfg["optim"]["onecycle"]["final_div_factor"],
        )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    # compound losses
    class_stats_path = os.path.join("data", "manifests", "class_stats.json")
    losses = build_losses(cfg["loss"], class_stats_path=class_stats_path)

    # curriculum for pos_tile_prob
    sched_cfg = cfg.get("sampling", {}).get(
        "pos_tile_prob_schedule", {"start": 0.8, "end": 0.5, "epochs": 20}
    )
    cur = PosTileProbScheduler(
        start=sched_cfg["start"], end=sched_cfg["end"], epochs=sched_cfg["epochs"]
    )

    # freeze encoder warmup
    if freeze_encoder_epochs > 0:
        for n, p in model.encoder.named_parameters():
            p.requires_grad_(False)
        logger.info(f"Encoder frozen for first {freeze_encoder_epochs} epochs")

    hist_path = os.path.join(run_dir, "logs", "history.jsonl")

    # manifest initialization
    manifest = {
        "epoch": 0,
        "global_step": 0,
        "steps_per_epoch": len(train_loader),
        "within_epoch_progress": "0.0%",
        "rng": _rng_pack(),
        "curriculum": cur.state_dict(),
        "config_snapshot_dir": os.path.join(run_dir, "cfg_snapshot"),
    }
    from plantseg_core.train.hooks import write_manifest

    write_manifest(run_dir, manifest)

    # training loop
    for epoch in range(1, epochs + 1):
        # update curriculum + optionally unfreeze
        current_pos = cur.value(epoch - 1)
        train_ds.pos_tile_prob = current_pos

        if epoch == (freeze_encoder_epochs + 1):
            for p in model.encoder.parameters():
                p.requires_grad_(True)
            logger.info("Encoder unfrozen")

        logger.info(f"Epoch {epoch}/{epochs} | pos_tile_prob={current_pos:.3f}")

        start_step = manifest["global_step"]
        steps_before = start_step
        model.train()

        # epoch train
        new_step, iters = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=opt,
            scaler=scaler,
            device=device,
            losses=losses,
            grad_clip=grad_clip,
            amp=amp,
            step_offset=start_step,
            log_every=log_every,
            hist_path=hist_path,
            run_dir=run_dir,
            scheduler=sched,
            channels_last=channels_last,
            dry_run=dry_run,
        )

        manifest["epoch"] = epoch
        manifest["global_step"] = new_step
        manifest["steps_per_epoch"] = len(train_loader)
        # compute progress within epoch (we completed it)
        manifest["within_epoch_progress"] = "100%"
        manifest["rng"] = _rng_pack()
        manifest["curriculum"] = cur.state_dict()
        write_manifest(run_dir, manifest)

        # end-of-epoch full snapshot
        finalize_epoch(
            run_dir, f"epoch_ep{epoch:03d}_end", model, opt, sched, scaler, amp=True
        )

        # quick val
        val_cfg = cfg.get("val", {})
        save_dir = (
            os.path.join(run_dir, "artifacts", "val_samples")
            if val_cfg.get("save_preds", True)
            else None
        )
        metrics = validate(
            model=model,
            loader=val_loader,
            device=device,
            channels_last=channels_last,
            save_dir=save_dir,
            max_images=val_cfg.get("max_images", 100),
            threshold=val_cfg.get("threshold", 0.5),
            hist_path=hist_path,
        )
        logger.info(
            f"Val mIoU={metrics['val_miou']:.4f}, IoU_fg={metrics['val_iou_fg']:.4f}"
        )

        if dry_run:
            logger.info("Dry-run complete. Exiting after first epoch.")
            break

    logger.info("Training complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML config (e.g., configs/stage1_binary_precise.yaml)",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="Run a couple iterations and exit."
    )
    ap.add_argument(
        "--resume-manifest",
        type=str,
        default=None,
        help="(Reserved) Path to a manifest.json to resume from.",
    )
    args = ap.parse_args()
    main(args.config, dry_run=args.dry_run, resume_manifest=args.resume_manifest)
