from __future__ import annotations
import argparse, os, json, torch
from plantseg_core.models.segmentor import Segmentor


def _resolve_symlink(p: str) -> str:
    import os

    if os.path.islink(p) or p.endswith(".symlink"):
        try:
            return os.readlink(p)
        except OSError:
            with open(p, "r") as f:
                return f.read().strip()
    return p


def main(
    ckpt_path: str,
    op_json: str,
    out_dir: str,
    onnx: bool = True,
    torchscript: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = Segmentor(out_channels=1, attention_blocks=2).to(device).eval()
    sd = torch.load(_resolve_symlink(ckpt_path), map_location=device)
    sd = sd.get("state_dict", sd)
    model.load_state_dict(sd, strict=False)

    with open(op_json, "r") as f:
        op = json.load(f)

    # Save thresholds & metadata
    with open(os.path.join(out_dir, "operating_point.json"), "w") as f:
        json.dump(op, f, indent=2)

    dummy = torch.randn(1, 3, 512, 512, device=device)
    if onnx:
        onnx_path = os.path.join(out_dir, "segmentor.onnx")
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={"input": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
        )
    if torchscript:
        ts = torch.jit.trace(model, dummy)
        ts.save(os.path.join(out_dir, "segmentor.ts"))

    print("[OK] Exported to", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="path to Segmentor checkpoint (.pt or symlink)",
    )
    ap.add_argument(
        "--op", type=str, required=True, help="operating_point.json from Stage 6"
    )
    ap.add_argument("--out", type=str, required=True, help="export dir")
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--no-ts", action="store_true")
    args = ap.parse_args()
    main(
        args.ckpt, args.op, args.out, onnx=not args.no_onnx, torchscript=not args.no_ts
    )
