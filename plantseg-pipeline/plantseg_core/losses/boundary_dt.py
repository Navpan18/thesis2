from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.morphology import binary_dilation
from skimage.segmentation import find_boundaries
from scipy.ndimage import distance_transform_edt
import numpy as np


class BoundaryDTLoss(nn.Module):
    """
    Boundary-aware auxiliary loss.
    Builds a distance map around GT boundaries (<= max_dist) and applies a BCE penalty
    weighted by proximity to boundary (closer = larger weight).

    weight: overall scalar weight applied to this term.
    max_dist: pixels from boundary to consider (e.g., 3).
    """

    def __init__(self, weight: float = 0.2, max_dist: int = 3):
        super().__init__()
        self.weight = weight
        self.max_dist = int(max(1, max_dist))

    @torch.no_grad()
    def _boundary_weight(self, gt_mask: torch.Tensor) -> torch.Tensor:
        """
        gt_mask: (N,1,H,W) float in {0,1}
        returns: (N,1,H,W) weight map in [0,1], high near boundary
        """
        gt_np = gt_mask.detach().cpu().numpy().astype(np.uint8)  # N,1,H,W
        N, _, H, W = gt_np.shape
        weights = np.zeros_like(gt_np, dtype=np.float32)

        for n in range(N):
            m = gt_np[n, 0]
            if m.max() == 0 and m.min() == 0:
                continue
            bnd = find_boundaries(m, mode="thick").astype(np.uint8)
            if bnd.sum() == 0:
                # fallback to dilated edges
                bnd = (m ^ binary_dilation(m)).astype(np.uint8)
            inv = 1 - bnd
            dist = distance_transform_edt(inv)
            w = np.clip((self.max_dist - dist) / self.max_dist, 0.0, 1.0)
            weights[n, 0] = w

        return torch.from_numpy(weights).to(gt_mask.device)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        w = self._boundary_weight(targets)
        # BCE on probabilities for stability near boundary (no logits)
        loss = F.binary_cross_entropy(
            probs.clamp(1e-6, 1 - 1e-6), targets, weight=w, reduction="mean"
        )
        return self.weight * loss
