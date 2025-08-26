from __future__ import annotations
import os
import random
import numpy as np

try:
    import torch
except Exception:
    torch = None  # allow CPU-only smoke tests without torch import errors


def set_seed(seed: int = 27) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
