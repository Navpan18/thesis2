from __future__ import annotations
import torch
import torch.nn as nn


class TopKDiceLoss(nn.Module):
    """
    Dice computed on top-k hardest pixels (by absolute error).
    Not used by default, but available for experiments.
    """

    def __init__(self, k: float = 0.3, eps: float = 1e-6, weight: float = 1.0):
        super().__init__()
        assert 0 < k <= 1, "k must be in (0,1]"
        self.k = k
        self.eps = eps
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        err = torch.abs(probs - targets)  # N,1,H,W
        N = err.numel()
        kN = max(1, int(self.k * N))
        topk_vals, topk_idx = torch.topk(err.view(-1), kN, largest=True, sorted=False)

        probs_k = probs.view(-1)[topk_idx]
        targets_k = targets.view(-1)[topk_idx]

        intersection = (probs_k * targets_k).sum()
        denom = probs_k.sum() + targets_k.sum()
        dice = (2 * intersection + self.eps) / (denom + self.eps)
        return self.weight * (1.0 - dice)
