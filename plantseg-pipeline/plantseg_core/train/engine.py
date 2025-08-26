from __future__ import annotations
import os, time, json, random
from typing import Dict, Any, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from plantseg_core.utils import append_history
from plantseg_core.losses.focal_tversky import FocalTverskyLoss
from plantseg_core.losses.weighted_ce import WeightedBinaryCELoss
from plantseg_core.losses.boundary_dt import BoundaryDTLoss
from plantseg_core.train.optimizers import build_optimizer, build_onecycle
from plantseg_core.train.hooks import (
    save_snapshot,
    update_last_good_symlink,
    write_manifest,
)

AUTOSAVE_STEP_INTERVAL = 200  # steps


def _rng_pack() -> Dict[str, Any]:
    pack = {"py_random": random.getstate(), "np_random": np.random.get_state()}
    try:
        pack["torch_rng"] = torch.get_rng_state().cpu().numpy().tolist()
        if torch.cuda.is_available():
            pack["torch_cuda_rng_all"] = [
                x.cpu().numpy().tolist() for x in torch.cuda.get_rng_state_all()
            ]
    except Exception:
        pass
    return pack


def _rng_unpack(pack: Dict[str, Any]):
    random.setstate(pack["py_random"])
    np.random.set_state(pack["np_random"])
    if "torch_rng" in pack:
        torch.set_rng_state(torch.tensor(pack["torch_rng"]))
    if "torch_cuda_rng_all" in pack and torch.cuda.is_available():
        states = [torch.tensor(x) for x in pack["torch_cuda_rng_all"]]
        torch.cuda.set_rng_state_all(states)


def build_dataloader(dataset, batch_size: int, num_workers: int, shuffle: bool = True):
    sampler = RandomSampler(dataset, replacement=False) if shuffle else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return loader, sampler


def build_losses(
    cfg_loss: Dict[str, Any], class_stats_path: str | None
) -> Tuple[Any, Any, Any]:
    ft_cfg = cfg_loss.get("focal_tversky", {})
    bdt_cfg = cfg_loss.get("boundary_dt", {})
    wce_cfg = cfg_loss.get("weighted_ce", {})
    ft = FocalTverskyLoss(
        **{
            k: v
            for k, v in ft_cfg.items()
            if k in ["alpha", "beta", "gamma", "eps", "weight"]
        }
    )
    bdt = BoundaryDTLoss(
        weight=bdt_cfg.get("weight", 0.2), max_dist=bdt_cfg.get("max_dist", 3)
    )
    wce = WeightedBinaryCELoss(
        class_stats_path=class_stats_path, weight=wce_cfg.get("weight", 0.2)
    )
    return ft, bdt, wce


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    losses,
    grad_clip: float,
    amp: bool,
    step_offset: int,
    log_every: int,
    hist_path: str,
    run_dir: str,
    scheduler=None,
    channels_last=False,
    dry_run=False,
) -> Tuple[int, int]:
    ft, bdt, wce = losses
    model.train()
    step = step_offset
    for it, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = ft(logits, y) + bdt(logits, y) + wce(logits, y)

        optimizer.zero_grad(set_to_none=True)
        if amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        step += 1
        if (step % log_every) == 0:
            append_history(
                hist_path,
                {"phase": "train", "step": step, "loss": float(loss.detach().cpu())},
            )

        if (step % AUTOSAVE_STEP_INTERVAL) == 0:
            # minimal sampler state (cursor not accessible; we record RNG + step)
            sampler_state = {"global_step": step}
            save_snapshot(
                os.path.join(run_dir, "checkpoints"),
                f"autosave_ep000_step{step:06d}",
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": (
                        scheduler.state_dict() if scheduler is not None else {}
                    ),
                    "scaler": scaler.state_dict() if amp else {},
                    "sampler": sampler_state,
                },
            )

        if dry_run and step - step_offset >= 2:
            break

    return step, it + 1  # steps, iters


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    channels_last: bool,
    save_dir: str | None = None,
    max_images: int | None = None,
    threshold: float = 0.5,
    hist_path: str | None = None,
) -> Dict[str, Any]:
    from plantseg_core.metrics.confusion import fast_confusion, iou_from_cm
    import cv2, os, numpy as np

    model.eval()
    cm = np.zeros((2, 2), dtype=np.int64)
    kept = 0
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for b, (x, y) in enumerate(loader):
        x = x.to(device)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        logits = model(x)
        probs = torch.sigmoid(logits).detach().cpu().numpy()  # N,1,H,W
        preds = (probs >= threshold).astype(np.uint8)
        gts = y.numpy().astype(np.uint8)

        for n in range(preds.shape[0]):
            cm += fast_confusion(preds[n, 0], gts[n, 0], num_classes=2)
            if save_dir and (max_images is None or kept < max_images):
                # save pred mask for quick visual checks
                pm = (preds[n, 0] * 255).astype(np.uint8)
                cv2.imwrite(os.path.join(save_dir, f"pred_{b:04d}_{n:02d}.png"), pm)
                kept += 1

    ious, miou = iou_from_cm(cm)
    out = {
        "val_cm": cm.tolist(),
        "val_iou_fg": float(ious[1] if len(ious) > 1 else 0.0),
        "val_miou": float(miou),
    }
    if hist_path:
        append_history(hist_path, {"phase": "val", **out})
    return out


def finalize_epoch(
    run_dir: str, epoch_tag: str, model, optimizer, scheduler, scaler, amp: bool
):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    save_snapshot(
        ckpt_dir,
        epoch_tag,
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else {},
            "scaler": scaler.state_dict() if amp else {},
            "sampler": {"epoch_end": True},
        },
    )
    update_last_good_symlink(ckpt_dir, f"{epoch_tag}.pt")
