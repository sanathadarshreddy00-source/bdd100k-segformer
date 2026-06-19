"""
Tool: Export trained SegFormer to ONNX format.

The exported model accepts a [1, 3, H, W] float32 input and outputs
[1, num_classes, H, W] logits at full input resolution (upsampled internally).

Output: runs/segment/<run>/weights/best.onnx

Usage:
    python tools/export_onnx.py --weights runs/segment/<run>/weights/best.pt
    python tools/export_onnx.py --weights ... --image_size 512 512
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths
from src.models.segformer import build_segformer


class SegFormerONNXWrapper(torch.nn.Module):
    """Wraps SegFormer to include the 1/4-scale logit upsample inside the graph."""

    def __init__(self, model, output_size):
        super().__init__()
        self.model       = model
        self.output_size = output_size

    def forward(self, pixel_values):
        outputs = self.model(pixel_values=pixel_values)
        logits  = outputs.logits
        return F.interpolate(logits, size=self.output_size, mode="bilinear", align_corners=False)


def main(args):
    print("=" * 60)
    print("TOOL: EXPORT TO ONNX")
    print("=" * 60)

    weights_path = Path(args.weights)
    run_dir      = weights_path.parent.parent
    run_cfg_path = run_dir / "experiment_config.yaml"
    cfg_path     = run_cfg_path if run_cfg_path.exists() else paths.PROJECT_ROOT / "configs" / "experiment_config.yaml"

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    image_size  = args.image_size or cfg["data"]["image_size"]
    num_classes = cfg["model"]["num_classes"]
    backbone    = cfg["model"]["backbone"]

    print(f"\n  Weights    : {weights_path}")
    print(f"  Image size : {image_size}")
    print(f"  Backbone   : {backbone}")

    # Load model
    model = build_segformer(backbone, num_classes, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    wrapper = SegFormerONNXWrapper(model, tuple(image_size))

    # Dummy input
    dummy = torch.randn(1, 3, image_size[0], image_size[1])

    out_path = weights_path.parent / "best.onnx"

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names  = ["images"],
        output_names = ["logits"],
        dynamic_axes = {
            "images": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version = 14,
        do_constant_folding = True,
    )

    print(f"\n  Exported: {out_path}")
    print(f"  Input  : [B, 3, {image_size[0]}, {image_size[1]}]  float32")
    print(f"  Output : [B, {num_classes}, {image_size[0]}, {image_size[1]}]  float32 (logits)")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export SegFormer to ONNX")
    parser.add_argument("--weights",    required=True, help="Path to best.pt")
    parser.add_argument("--image_size", nargs=2, type=int, default=None,
                        help="Export image size H W (default: from config)")
    args = parser.parse_args()
    main(args)
