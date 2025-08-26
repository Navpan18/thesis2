from __future__ import annotations
import json, os
import torch
import torch.nn as nn


class WeightedBinaryCELoss(nn.Module):
    """
    Binary CE with logits, using pos_weight = bg/fg derived from class_stats.json.
    If stats not found, defaults to pos_weight=1.0.
    """

    def __init__(self, class_stats_path: str | None = None, weight: float = 1.0):
        super().__init__()
        pos_weight = 1.0
        if class_stats_path and os.path.exists(class_stats_path):
            try:
                with open(class_stats_path, "r") as f:
                    stats = json.load(f)
                bg = float(stats.get("background", 1.0))
                fg = float(stats.get("foreground", 1.0))
                if fg > 0:
                    pos_weight = bg / fg
            except Exception:
                pos_weight = 1.0
        self.loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight]), reduction="mean"
        )
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # matches BCELoss expectations: N,C,H,W with C=1
        return self.weight * self.loss(logits, targets)
