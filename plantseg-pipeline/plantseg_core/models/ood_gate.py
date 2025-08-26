from __future__ import annotations
import numpy as np
import torch


@torch.no_grad()
def energy_score_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """
    Binary energy (lower is more confident).
    E(x) = -logsumexp([logit_bg, logit_fg]) with logit_bg = 0, logit_fg = logits
    """
    # Treat bg logit as 0, fg as given; logsumexp([0, s]) = log(1 + exp(s))
    s = logits
    e = -torch.log1p(torch.exp(s))
    return e


@torch.no_grad()
def entropy_from_probs(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Binary entropy H(p) = -(p log p + (1-p) log (1-p))
    """
    p = probs.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
