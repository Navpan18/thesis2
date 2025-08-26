from __future__ import annotations
import logging
import os
import json
import time
from typing import Dict, Any


def get_logger(
    log_dir: str, name: str = "plantseg", level: int = logging.INFO
) -> logging.Logger:
    """
    Create a stdout + file logger under `log_dir/train.log`.
    Re-entrant: clears previous handlers for idempotency in scripts.
    """
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Clear old handlers to avoid dupes if reimported
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
    fh.setFormatter(fmt)
    fh.setLevel(level)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(level)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def append_history(history_path: str, payload: Dict[str, Any]) -> None:
    """
    Append a JSON line with a timestamp to history file.
    """
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    payload = dict(payload)
    payload["ts"] = time.time()
    with open(history_path, "a") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
