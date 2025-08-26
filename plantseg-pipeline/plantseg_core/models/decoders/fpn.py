from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence


class FPNDecoder(nn.Module):
    """
    Lightweight FPN head. Expects a list of encoder features [C2..C5].
    Produces a single-resolution logit map at input resolution (upsampled).
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (48, 120, 352, 1408),
        fpn_channels: int = 192,
        out_channels: int = 1,
    ):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, fpn_channels, kernel_size=1) for c in in_channels]
        )
        self.smooth = nn.ModuleList(
            [
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)
                for _ in in_channels
            ]
        )
        self.head = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels, out_channels, kernel_size=1),
        )

        # init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feats: Sequence[torch.Tensor]) -> torch.Tensor:
        assert len(feats) == 4, "FPNDecoder expects 4 feature maps [C2,C3,C4,C5]"
        c2, c3, c4, c5 = feats

        p5 = self.lateral[3](c5)
        p4 = self.lateral[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lateral[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")

        # optional smoothing on the lowest pyramid (others can be added if desired)
        p2 = self.smooth[0](p2)
        out = self.head(p2)
        return out
