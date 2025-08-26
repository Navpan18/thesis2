from __future__ import annotations
import torch
import torch.nn as nn
import torchvision.models as tv


class EncoderEffB2(nn.Module):
    """
    EfficientNet-B2 backbone using torchvision weights.
    Returns multi-scale feature maps suitable for FPN.
    Output channels (approx): [48, 120, 352, 1408]
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tv.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        m = tv.efficientnet_b2(weights=weights)

        # torchvision efficientnet_b2.features is a Sequential of blocks
        # We group them into 4 pyramid levels (C2..C5)
        self.stem = nn.Sequential(m.features[0])  # 24
        self.b1 = nn.Sequential(m.features[1])  # 24
        self.b2 = nn.Sequential(m.features[2])  # 48 (C2)
        self.b3 = nn.Sequential(m.features[3])  # 120 (C3)
        self.b4 = nn.Sequential(*m.features[4:7])  # 352 (C4)
        self.b5 = nn.Sequential(*m.features[7:])  # 1408 (C5)

    def forward(self, x: torch.Tensor):
        x0 = self.stem(x)  # 24
        x1 = self.b1(x0)  # 24
        c2 = self.b2(x1)  # 48
        c3 = self.b3(c2)  # 120
        c4 = self.b4(c3)  # 352
        c5 = self.b5(c4)  # 1408
        return [c2, c3, c4, c5]
