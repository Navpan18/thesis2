from __future__ import annotations
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR


def build_optimizer(model, lr: float = 3e-4, weight_decay: float = 1e-4):
    return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_onecycle(
    optimizer,
    max_lr: float,
    total_steps: int,
    pct_start: float = 0.1,
    div_factor: float = 25.0,
    final_div_factor: float = 100.0,
):
    return OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy="cos",
        div_factor=div_factor,
        final_div_factor=final_div_factor,
        three_phase=False,
    )
