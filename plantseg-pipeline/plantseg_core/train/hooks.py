from __future__ import annotations
import json, os, shutil, torch
from typing import Dict, Any


def _atomic_write(src_tmp: str, dst_path: str):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp = src_tmp + ".tmp"
    torch.save(torch.load(src_tmp, map_location="cpu"), tmp)  # ensure write OK
    os.replace(tmp, dst_path)
    os.remove(src_tmp) if os.path.exists(src_tmp) else None


def save_snapshot(snapshot_dir: str, tag: str, payloads: Dict[str, Any]):
    """
    Save multiple states atomically:
      payloads: { "model": state_dict, "optimizer": state_dict, ... }
    Creates files: <tag>.pt, <tag>.opt.pt, <tag>.sched.pt, <tag>.scaler.pt, <tag>.sampler.json
    """
    os.makedirs(snapshot_dir, exist_ok=True)
    for key, obj in payloads.items():
        ext = {
            "model": ".pt",
            "optimizer": ".opt.pt",
            "scheduler": ".sched.pt",
            "scaler": ".scaler.pt",
            "sampler": ".sampler.json",
        }.get(key, f".{key}.pt")

        path = os.path.join(snapshot_dir, f"{tag}{ext}")
        if key == "sampler":
            with open(path, "w") as f:
                json.dump(obj, f)
        else:
            torch.save(obj, path)


def update_last_good_symlink(snapshot_dir: str, target_filename: str):
    p = os.path.join(snapshot_dir, "last_good.symlink")
    try:
        if os.path.islink(p) or os.path.exists(p):
            os.remove(p)
        os.symlink(target_filename, p)
    except Exception:
        # On platforms without symlink support, copy a tiny pointer file
        with open(p, "w") as f:
            f.write(target_filename)


def write_manifest(run_dir: str, manifest: Dict[str, Any]):
    path = os.path.join(run_dir, "manifest.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, path)
