"""
Script 07: Video inference — run segmentation on a driving video and save overlay MP4.

Accepts:
  --video   path to a .mp4 / .mov / .avi video file
  --frames  path to a folder of JPEG/PNG frames (alternative to --video)

Output: runs/segment/videos/demo_<timestamp>/overlay.mp4

Usage:
    python scripts/07_video_inference.py --weights runs/segment/<run>/weights/best.pt --video path/to/clip.mp4
    python scripts/07_video_inference.py --weights ... --frames path/to/frames/ --fps 30
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths
from src.utils.visualize import load_palette, overlay_mask_on_image
from src.models.segformer import build_segformer, segformer_forward
from src.data.transforms import get_val_transforms

BDD_YAML = paths.PROJECT_ROOT / "configs" / "bdd100k.yaml"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_frame(frame_bgr, image_size):
    """BGR uint8 → normalised [1, 3, H, W] tensor."""
    rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    resized = cv2.resize(rgb, (image_size[1], image_size[0]))
    tensor  = torch.from_numpy((resized - IMAGENET_MEAN) / IMAGENET_STD).permute(2, 0, 1).unsqueeze(0)
    return tensor


@torch.no_grad()
def predict_frame(model, frame_tensor, original_hw, device):
    """Run model on one frame, return predicted mask at original resolution."""
    frame_tensor = frame_tensor.to(device)
    logits = segformer_forward(model, frame_tensor, tuple(original_hw))
    pred   = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    return pred


def get_frames_from_video(video_path: Path):
    """Yield (frame_bgr, fps) from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame, fps
    cap.release()


def get_frames_from_folder(folder: Path):
    """Yield (frame_bgr, None) from a sorted folder of images."""
    exts = {".jpg", ".jpeg", ".png"}
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in exts)
    for f in files:
        frame = cv2.imread(str(f))
        if frame is not None:
            yield frame, None


def main(args):
    print("=" * 65)
    print("STEP 07: VIDEO INFERENCE")
    print("=" * 65)

    with open(BDD_YAML) as f:
        bdd_cfg = yaml.safe_load(f)
    palette     = bdd_cfg["palette"]
    num_classes = bdd_cfg["num_classes"]

    weights_path = Path(args.weights)
    run_dir      = weights_path.parent.parent
    run_cfg_path = run_dir / "experiment_config.yaml"
    cfg_path     = run_cfg_path if run_cfg_path.exists() else paths.PROJECT_ROOT / "configs" / "experiment_config.yaml"

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device     = f"cuda:{cfg['training']['device']}" if torch.cuda.is_available() else "cpu"
    image_size = cfg["data"]["image_size"]

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_segformer(cfg["model"]["backbone"], num_classes, pretrained=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    print(f"  Weights loaded from {weights_path}")

    # ── Frame source ──────────────────────────────────────────────────────────
    if args.video:
        source_path = Path(args.video)
        frames_gen  = get_frames_from_video(source_path)
        print(f"  Source: video {source_path.name}")
    elif args.frames:
        source_path = Path(args.frames)
        frames_gen  = get_frames_from_folder(source_path)
        print(f"  Source: frames folder {source_path}")
    else:
        print("ERROR: provide --video or --frames")
        sys.exit(1)

    # ── Output video writer ───────────────────────────────────────────────────
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir    = paths.VIDEOS / f"demo_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path   = out_dir / "overlay.mp4"

    writer     = None
    fps_out    = args.fps
    frame_count = 0

    print(f"  Output: {out_path}")
    print(f"  Processing frames...")

    for frame_bgr, fps_detected in tqdm(frames_gen):
        H, W = frame_bgr.shape[:2]

        if fps_out is None:
            fps_out = fps_detected or 30.0

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps_out, (W, H))

        # Inference
        frame_tensor = preprocess_frame(frame_bgr, image_size)
        pred_mask    = predict_frame(model, frame_tensor, (H, W), device)

        # Overlay
        frame_rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        overlay_rgb  = overlay_mask_on_image(frame_rgb, pred_mask, palette, alpha=0.5)
        overlay_bgr  = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

        writer.write(overlay_bgr)
        frame_count += 1

    if writer:
        writer.release()

    print(f"\n  Processed {frame_count} frames.")
    print(f"  Saved to: {out_path}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SegFormer on a video and save overlay MP4")
    parser.add_argument("--weights", required=True,       help="Path to best.pt")
    parser.add_argument("--video",   type=str, default=None, help="Path to input video file")
    parser.add_argument("--frames",  type=str, default=None, help="Path to folder of frames")
    parser.add_argument("--fps",     type=float, default=None, help="Output FPS (auto-detected if not set)")
    args = parser.parse_args()
    main(args)
