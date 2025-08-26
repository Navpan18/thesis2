from __future__ import annotations
import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    """
    Single-parameter temperature scaling for binary logits.
    """

    def __init__(self, init_T: float = 1.0):
        super().__init__()
        self.logT = nn.Parameter(torch.tensor(float(init_T)).log())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        T = torch.exp(self.logT)
        return logits / T.clamp_min(1e-6)


def fit_temperature(model, val_loader, device="cuda:0", max_iter=100, lr=5e-2):
    """
    Fit temperature by minimizing BCEWithLogitsLoss on val set.
    """
    scaler = TemperatureScaler().to(device)
    opt = torch.optim.LBFGS([scaler.logT], lr=lr, max_iter=max_iter)
    bce = nn.BCEWithLogitsLoss()

    def _closure():
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        with torch.no_grad():
            model.eval()
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss_sum += bce(scaler(logits), y).item()
        loss = torch.tensor(
            loss_sum / len(val_loader), device=device, requires_grad=True
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return scaler
