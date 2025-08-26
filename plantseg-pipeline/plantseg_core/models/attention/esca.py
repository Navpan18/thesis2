from __future__ import annotations
import torch
import torch.nn as nn


class ESCA(nn.Module):
    """
    Efficient Small Channel Attention:
    Channel-wise gating using only 1x1 convs on global pooled descriptors,
    to emphasize channels that correlate with tiny lesion cues.
    """

    def __init__(self, channels: int, squeeze: float = 0.5):
        super().__init__()
        hidden = max(8, int(channels * squeeze))
        self.conv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="linear")
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # global average pooling as descriptor
        w = x.mean(dim=(2, 3), keepdim=True)  # B x C x 1 x 1
        w = self.conv2(self.act(self.conv1(w)))  # B x C x 1 x 1
        return x * self.gate(w)
