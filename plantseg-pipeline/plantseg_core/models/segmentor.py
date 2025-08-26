from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.efficientnet_b2 import EncoderEffB2
from .decoders.fpn import FPNDecoder
from .attention.esca import ESCA


class Segmentor(nn.Module):
    """
    Hybrid segmentor:
      - Encoder: EfficientNet-B2
      - Attention: ESCA on each pyramid level (configurable count)
      - Decoder: FPN
    """

    def __init__(self, out_channels: int = 1, attention_blocks: int = 2):
        super().__init__()
        self.encoder = EncoderEffB2(pretrained=True)
        # Pyramid channels: [48, 120, 352, 1408]
        self.esca2 = ESCA(48)
        self.esca3 = ESCA(120)
        self.esca4 = ESCA(352)
        self.esca5 = ESCA(1408)
        self.att_blocks = max(0, int(attention_blocks))

        self.decoder = FPNDecoder(
            in_channels=(48, 120, 352, 1408),
            fpn_channels=192,
            out_channels=out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c2, c3, c4, c5 = self.encoder(x)
        if self.att_blocks >= 1:
            c2 = self.esca2(c2)
        if self.att_blocks >= 2:
            c3 = self.esca3(c3)
        if self.att_blocks >= 3:
            c4 = self.esca4(c4)
        if self.att_blocks >= 4:
            c5 = self.esca5(c5)

        logits = self.decoder([c2, c3, c4, c5])
        logits = F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits
