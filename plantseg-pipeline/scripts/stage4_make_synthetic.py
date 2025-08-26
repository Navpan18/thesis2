from __future__ import annotations
import argparse, os, random, glob, cv2
from plantseg_core.utils import load_config
from plantseg_core.dataio.copy_paste import build_lesion_bank, poisson_blend


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    s4 = cfg["stage4"]
    d = cfg["dataset"]

    build_lesion_bank(
        d["images"]["train"],
        d["masks"]["train"],
        s4["bank_dir"],
        min_area=s4["min_area"],
        patch_size=s4["patch_size"],
        max_per_image=s4["max_per_image"],
    )

    # optional: preview some copy-paste blends
    bank = sorted(glob.glob(os.path.join(s4["bank_dir"], "*.png")))
    imgs = sorted(glob.glob(os.path.join(d["images"]["train"], "*.*")))
    os.makedirs(s4["preview_dir"], exist_ok=True)
    for i in range(min(s4["num_previews"], len(imgs))):
        base = cv2.imread(imgs[i], cv2.IMREAD_COLOR)
        patch = cv2.imread(random.choice(bank), cv2.IMREAD_UNCHANGED)
        h, w = base.shape[:2]
        cy, cx = random.randint(h // 4, 3 * h // 4), random.randint(w // 4, 3 * w // 4)
        out = poisson_blend(base, patch, (cy, cx))
        cv2.imwrite(os.path.join(s4["preview_dir"], f"preview_{i:03d}.png"), out)
    print("[OK] Synthetic lesion bank built & previews saved.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    main(args.config)
