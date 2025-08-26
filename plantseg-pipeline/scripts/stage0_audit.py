import argparse, os, glob, cv2, numpy as np, json
from plantseg_core.utils import load_config, get_logger
from plantseg_core.metrics.confusion import fast_confusion, iou_from_cm


def audit_split(img_dir, mask_dir):
    stats = []
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.*")))
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(mask_dir, stem + ".png")
        if not os.path.exists(mp):
            continue
        mask = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[..., 0]
        total = mask.size
        fg = (mask > 0).sum()
        stats.append(
            dict(name=stem, total=int(total), fg=int(fg), ratio=float(fg / total))
        )
    return stats


def main(cfg_path):
    cfg = load_config(cfg_path)
    out_dir = "data/manifests"
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger(out_dir, "audit")

    # audit per split
    manifests = {}
    for split in ["train", "val", "test"]:
        s = audit_split(cfg["dataset"]["images"][split], cfg["dataset"]["masks"][split])
        manifests[split] = s
        logger.info(f"{split}: {len(s)} images audited")

    # class stats = foreground/background pixel totals
    total_fg = sum([r["fg"] for split in manifests.values() for r in split])
    total_px = sum([r["total"] for split in manifests.values() for r in split])
    bg = total_px - total_fg
    class_stats = {"background": int(bg), "foreground": int(total_fg)}
    with open(os.path.join(out_dir, "class_stats.json"), "w") as f:
        json.dump(class_stats, f, indent=2)

    # histogram of fg ratios
    ratios = [r["ratio"] for split in manifests.values() for r in split]
    hist, bins = np.histogram(ratios, bins=10, range=(0, 1))
    with open(os.path.join(out_dir, "size_histograms.json"), "w") as f:
        json.dump({"bins": bins.tolist(), "hist": hist.tolist()}, f, indent=2)

    # human report
    with open(os.path.join(out_dir, "audit_report.md"), "w") as f:
        f.write("# Audit Report\n\n")
        f.write(f"Total images: {sum(len(s) for s in manifests.values())}\n\n")
        f.write(f"Foreground pixels: {total_fg} ({100*total_fg/total_px:.4f}%)\n\n")
        f.write("Histogram (ratio of fg per image):\n\n")
        f.write(str(list(zip(bins.tolist(), hist.tolist()))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    main(args.config)
