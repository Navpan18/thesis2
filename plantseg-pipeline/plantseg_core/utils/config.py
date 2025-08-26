from __future__ import annotations
import os
import yaml
from typing import Any, Dict


def load_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML config. Supports a top-level 'include' key (string path).
    The included file is loaded first, then the current file overrides keys.
    """
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    if "include" in cfg:
        inc = cfg["include"]
        if not isinstance(inc, str):
            raise TypeError("'include' must be a string path to a YAML file")
        base = load_config(inc)
        # Current file overrides base
        merged = {**base, **{k: v for k, v in cfg.items() if k != "include"}}
        return merged

    return cfg
