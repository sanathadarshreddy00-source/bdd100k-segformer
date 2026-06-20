"""Unified logging wrapper — W&B (primary) + TensorBoard (fallback).

Usage in training loop:
    logger = SegLogger(cfg, run_dir)
    logger.log_scalars({"train/loss": 0.5, "train/miou": 0.42}, step=10)
    logger.log_images({"val/pred_overlay": img_array}, step=10)
    logger.finish()
"""
from pathlib import Path
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class SegLogger:
    """Thin wrapper that logs to W&B and/or TensorBoard.

    Controlled by experiment_config.yaml:
        logging.use_wandb:   true/false
        logging.tensorboard: true/false
    """

    def __init__(self, cfg: dict, run_dir: Path):
        self.run_dir  = Path(run_dir)
        log_cfg       = cfg.get("logging", {})

        self.use_wandb = log_cfg.get("use_wandb", False) and WANDB_AVAILABLE

        # TensorBoard — import lazily so TF is never loaded when tensorboard=false
        self.writer = None
        self.use_tb = False
        if log_cfg.get("tensorboard", True):
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.use_tb = True
                tb_dir = self.run_dir / "tensorboard"
                tb_dir.mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(log_dir=str(tb_dir))
            except ImportError:
                pass

        # W&B
        if self.use_wandb:
            wandb.init(
                project=log_cfg.get("project_name", "bdd100k-segformer"),
                name=cfg.get("experiment", {}).get("name", "run"),
                config=cfg,
                dir=str(self.run_dir),
            )
        elif log_cfg.get("use_wandb", False) and not WANDB_AVAILABLE:
            print("Warning: use_wandb=true but wandb is not installed.")

    def log_scalars(self, metrics: dict, step: int):
        """Log scalar metrics dict at given global step."""
        if self.writer:
            for k, v in metrics.items():
                self.writer.add_scalar(k, v, step)
        if self.use_wandb:
            wandb.log(metrics, step=step)

    def log_images(self, images: dict, step: int):
        """Log images. Values must be H×W×3 uint8 numpy arrays."""
        if self.writer:
            for k, v in images.items():
                # TensorBoard expects [C, H, W]
                self.writer.add_image(k, v.transpose(2, 0, 1), step)
        if self.use_wandb:
            wandb.log({k: wandb.Image(v) for k, v in images.items()}, step=step)

    def finish(self):
        if self.writer:
            self.writer.close()
        if self.use_wandb:
            wandb.finish()
