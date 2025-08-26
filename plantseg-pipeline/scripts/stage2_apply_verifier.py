from __future__ import annotations
import argparse, os, csv, cv2, numpy as np, torch
from plantseg_core.models.verifier import VerifierTinyCNN


def main(props_dir: str, verifier_ckpt: str, out_dir: str, thr: float = 0.5):
    crops_dir = os.path.join(props_dir, "crops")
    index_csv = os.path.join(props_dir, "props_index.csv")
    os.makedirs(out_dir, exist_ok=True)

    # load verifier
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ver = VerifierTinyCNN().to(device).eval()
    sd = torch.load(verifier_ckpt, map_location=device)
    sd = sd.get("state_dict", sd)
    ver.load_state_dict(sd, strict=False)

    # group proposals per image
    per_img = {}
    with open(index_csv, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            stem = row["stem"]
            kid = int(row["comp_id"])
            entry = {
                "bbox": (
                    int(row["y0"]),
                    int(row["x0"]),
                    int(row["y1"]),
                    int(row["x1"]),
                ),
                "area": int(row["area"]),
                "crop_path": os.path.join(crops_dir, f"{stem}_k{kid:03d}.png"),
                "label": int(row["label"]),
            }
            per_img.setdefault(stem, []).append(entry)

    # create refined masks
    for stem, comps in per_img.items():
        # infer each crop
        keep = []
        for e in comps:
            img = cv2.imread(e["crop_path"], cv2.IMREAD_COLOR)
            x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = ((x - mean) / std).transpose(2, 0, 1)[None, ...]
            xt = torch.from_numpy(x).to(device)
            with torch.no_grad():
                p = torch.sigmoid(ver(xt).squeeze(1)).item()
            if p >= thr:
                keep.append(e["bbox"])

        # build mask from kept boxes (approximation using bboxes; could rasterize original components if stored)
        # Here we reconstruct by drawing filled rectangles. If you want exact shapes, store component rasters in props.
        # As a compromise, we write boxes; morphology (Stage-5) will smooth.
        # To reconstruct exact shapes, you can store per-component binary masks during proposals.
        if not keep:
            H = 1024
            W = 1024  # fallback; can't infer original size — try reading a sample crop
            try:
                samp = cv2.imread(comps[0]["crop_path"], cv2.IMREAD_COLOR)
                H = W = samp.shape[0]
            except Exception:
                pass
            out = np.zeros((H, W), dtype=np.uint8)
        else:
            # guess canvas size from max coords
            H = max(b[2] for b in keep)
            W = max(b[3] for b in keep)
            out = np.zeros((H, W), dtype=np.uint8)
            for y0, x0, y1, x1 in keep:
                out[y0:y1, x0:x1] = 1

        cv2.imwrite(os.path.join(out_dir, f"{stem}.png"), (out * 255).astype(np.uint8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--props",
        type=str,
        required=True,
        help=".../experiments/stage2_cascade/runs/props_val/proposals",
    )
    ap.add_argument("--verifier", type=str, required=True, help=".../verifier_best.pt")
    ap.add_argument(
        "--out", type=str, required=True, help="output dir for refined masks"
    )
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()
    main(args.props, args.verifier, args.out, args.thr)
