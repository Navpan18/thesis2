from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def _grid(h, w, tile, stride):
    ys = list(range(0, max(1, h - tile + 1), stride)) or [0]
    xs = list(range(0, max(1, w - tile + 1), stride)) or [0]
    if ys[-1] != h - tile:
        ys.append(max(0, h - tile))
    if xs[-1] != w - tile:
        xs.append(max(0, w - tile))
    return ys, xs


@torch.no_grad()
def infer_sliding(
    model,
    img_tensor,
    tile=512,
    stride=384,
    device="cuda:0",
    amp=True,
    channels_last=True,
):
    """
    img_tensor: (1,3,H,W) float normalized tensor (RGB, ImageNet stats).
    Returns prob map (H,W) in [0,1].
    """
    model.eval()
    _, _, H, W = img_tensor.shape
    ys, xs = _grid(H, W, tile, stride)
    prob = torch.zeros((1, 1, H, W), device=device)
    norm = torch.zeros((1, 1, H, W), device=device)

    for y in ys:
        for x in xs:
            tile_img = img_tensor[:, :, y : y + tile, x : x + tile]
            if channels_last:
                tile_img = tile_img.to(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logit = model(tile_img)
                p = torch.sigmoid(logit)
            prob[:, :, y : y + tile, x : x + tile] += p
            norm[:, :, y : y + tile, x : x + tile] += 1.0

    prob = prob / norm.clamp_min(1e-6)
    return prob.squeeze(0).squeeze(0).detach().cpu().numpy()
