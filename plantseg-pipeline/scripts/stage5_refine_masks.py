from __future__ import annotations
import argparse
from plantseg_core.infer.postprocess import refine_dir

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=str,
        required=True,
        help="dir with raw masks (binary or probs .npy)",
    )
    ap.add_argument(
        "--output", type=str, required=True, help="dir to write refined masks"
    )
    ap.add_argument("--min-area", type=int, default=16)
    ap.add_argument("--close", type=int, default=3)
    ap.add_argument("--fill", action="store_true")
    args = ap.parse_args()
    refine_dir(
        args.input,
        args.output,
        min_area=args.min_area,
        close_kernel=args.close,
        hole_fill=args.fill,
    )
