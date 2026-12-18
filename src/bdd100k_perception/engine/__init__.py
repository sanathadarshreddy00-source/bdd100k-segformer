"""Training, checkpointing, and reproducibility engine for BDD100K multi-task models."""

from bdd100k_perception.engine.checkpoint import load_checkpoint, save_checkpoint
from bdd100k_perception.engine.hardware import (
    HardwareProfile,
    configure_cuda_backend,
    detect_hardware_profile,
    select_hardware_profile,
)
from bdd100k_perception.engine.reproducibility import set_seed
from bdd100k_perception.engine.trainer import (
    build_optimizer,
    build_scheduler,
    fit,
    train_one_epoch,
)

__all__ = [
    "HardwareProfile",
    "build_optimizer",
    "build_scheduler",
    "configure_cuda_backend",
    "detect_hardware_profile",
    "fit",
    "load_checkpoint",
    "save_checkpoint",
    "select_hardware_profile",
    "set_seed",
    "train_one_epoch",
]
