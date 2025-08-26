from __future__ import annotations
import torch
import torch.nn as nn


class FocalTverskyLoss(nn.Module):
    """
    Binary Focal-Tversky Loss.
    alpha: weight for FP penalty; beta: weight for FN penalty.
    gamma > 1 emphasizes hard examples.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.2,
        eps: float = 1e-6,
        weight: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eps = eps
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (N,1,H,W); targets: (N,1,H,W) in {0,1}
        probs = torch.sigmoid(logits)
        gt = targets

        dims = (0, 2, 3)
        tp = torch.sum(probs * gt, dims)
        fp = torch.sum(probs * (1 - gt), dims)
        fn = torch.sum((1 - probs) * gt, dims)

        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        focal_tversky = torch.pow((1.0 - tversky), self.gamma)
        return self.weight * focal_tversky.mean()
