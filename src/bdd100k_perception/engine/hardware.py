"""Hardware auto-profiling and CUDA backend configuration for training & evaluation."""

from __future__ import annotations

import ctypes
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


def _detect_system_ram_gb() -> float:
    """Detect effective host RAM in GiB (honoring Linux cgroup limits when present)."""
    host_bytes = 0
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                host_bytes = int(stat.ullTotalPhys)
        except Exception:
            host_bytes = 0
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        host_bytes = kb * 1024
                        break
            except Exception:
                host_bytes = 0
        if host_bytes <= 0 and hasattr(os, "sysconf"):
            try:
                host_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
            except (ValueError, OSError):
                host_bytes = 0

        for cg_path in (
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ):
            if cg_path.is_file():
                try:
                    raw = cg_path.read_text(encoding="utf-8").strip()
                    if raw and raw != "max":
                        cg_bytes = int(raw)
                        # Ignore sentinel "unlimited" values reported by some kernels.
                        if 0 < cg_bytes < (1 << 50):
                            host_bytes = min(host_bytes, cg_bytes) if host_bytes > 0 else cg_bytes
                except Exception:
                    pass

    if host_bytes <= 0:
        return 16.0
    return round(float(host_bytes) / float(1024**3), 2)


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved hardware-aware training and evaluation settings."""

    device_name: str
    vram_gb: float
    system_ram_gb: float
    compute_capability: tuple[int, int]
    cpu_count: int
    precision: str
    use_tf32: bool
    batch_size: int
    val_batch_size: int
    lr_scale: float
    num_workers: int
    prefetch_factor: int
    val_workers: int
    val_prefetch_factor: int
    pin_memory: bool
    channels_last: bool
    compile_model: bool
    steps_per_epoch_hint: int
    tier_label: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to plain JSON-compatible primitives."""
        payload = asdict(self)
        payload["compute_capability"] = list(self.compute_capability)
        return payload


def select_hardware_profile(
    *,
    device_name: str,
    vram_gb: float,
    compute_capability: tuple[int, int],
    cpu_count: int,
    bf16_supported: bool = False,
    has_cuda: bool = True,
    base_batch_size: int = 8,
    base_steps_per_epoch: int = 2500,
    allow_compile: bool = True,
    is_windows: bool = False,
    system_ram_gb: float = 64.0,
) -> HardwareProfile:
    """Choose throughput-optimal settings deterministically from GPU/CPU/RAM specs.

    Rules encoded:
    1. Precision & TF32: use ``bf16`` + ``TF32`` on Ampere+ (sm >= 8.0), else ``fp16``.
    2. VRAM-tiered batch sizing + square-root LR scaling relative to ``base_batch_size``.
    3. Host-RAM-bounded CPU workers, ``prefetch_factor``, and ``val_batch_size`` so
       prefetched IPC queues cannot exhaust system RAM or ``/dev/shm``.
    4. ``channels_last`` memory layout on CUDA and ``torch.compile`` on >=20 GB Linux GPUs.
    5. Proportional ``steps_per_epoch_hint`` keeping images seen per epoch roughly fixed.
    """
    cpus = max(1, int(cpu_count))
    base_bs = max(1, int(base_batch_size))
    ram_gb = max(0.0, float(system_ram_gb))

    if not has_cuda or vram_gb <= 0.0:
        cpu_bs = min(4, base_bs)
        cpu_workers = 0 if cpus <= 2 else min(2, cpus)
        return HardwareProfile(
            device_name=device_name or "CPU",
            vram_gb=0.0,
            system_ram_gb=round(ram_gb, 2),
            compute_capability=(0, 0),
            cpu_count=cpus,
            precision="fp32",
            use_tf32=False,
            batch_size=cpu_bs,
            val_batch_size=cpu_bs,
            lr_scale=round(math.sqrt(cpu_bs / base_bs), 4),
            num_workers=cpu_workers,
            prefetch_factor=2,
            val_workers=cpu_workers,
            val_prefetch_factor=2,
            pin_memory=False,
            channels_last=False,
            compile_model=False,
            steps_per_epoch_hint=max(1, int(base_steps_per_epoch)),
            tier_label="CPU",
        )

    major, minor = int(compute_capability[0]), int(compute_capability[1])
    is_ampere_plus = major >= 8
    precision = "bf16" if (is_ampere_plus and bf16_supported) else "fp16"
    use_tf32 = is_ampere_plus

    if vram_gb >= 70.0:
        batch_size, val_batch_size = 32, 64
        wants_compile = True
        tier_label = "High-VRAM Datacenter (>=70 GB)"
    elif vram_gb >= 36.0:
        batch_size, val_batch_size = 24, 48
        wants_compile = True
        tier_label = "Datacenter (>=36 GB)"
    elif vram_gb >= 20.0:
        batch_size, val_batch_size = 16, 32
        wants_compile = True
        tier_label = "Workstation (>=20 GB)"
    elif vram_gb >= 12.0:
        batch_size, val_batch_size = 8, 16
        wants_compile = False
        tier_label = "Mid-VRAM (>=12 GB)"
    elif vram_gb >= 7.5:
        batch_size, val_batch_size = 8, 16
        wants_compile = False
        tier_label = "Consumer-VRAM (8-12 GB)"
    else:
        batch_size, val_batch_size = 4, 8
        wants_compile = False
        tier_label = "Compact-VRAM (<7.5 GB)"

    if is_windows:
        num_workers = 0
        prefetch_factor = 2
        val_workers = 0
        val_prefetch_factor = 2
        wants_compile = False
    else:
        num_workers = max(2, min(8, cpus))
        if ram_gb < 16.0:
            num_workers = min(num_workers, 2)
            prefetch_factor = 2
            val_batch_size = min(val_batch_size, 8)
            val_workers = min(num_workers, 2)
            val_prefetch_factor = 2
        elif ram_gb < 32.0:
            num_workers = min(num_workers, 4)
            prefetch_factor = 2
            val_batch_size = min(val_batch_size, 16)
            val_workers = min(num_workers, 2)
            val_prefetch_factor = 2
        elif ram_gb < 64.0:
            num_workers = min(num_workers, 6)
            prefetch_factor = 2
            val_batch_size = min(val_batch_size, 24)
            val_workers = min(num_workers, 4)
            val_prefetch_factor = 2
        else:
            num_workers = min(num_workers, 8)
            prefetch_factor = 3 if num_workers >= 4 else 2
            val_batch_size = min(val_batch_size, 32)
            val_workers = min(num_workers, 4)
            val_prefetch_factor = 2
    lr_scale = round(math.sqrt(batch_size / base_bs), 4)
    steps_hint = max(500, int(round(base_steps_per_epoch * (base_bs / batch_size))))

    return HardwareProfile(
        device_name=device_name,
        vram_gb=round(float(vram_gb), 2),
        system_ram_gb=round(ram_gb, 2),
        compute_capability=(major, minor),
        cpu_count=cpus,
        precision=precision,
        use_tf32=use_tf32,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        lr_scale=lr_scale,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        val_workers=val_workers,
        val_prefetch_factor=val_prefetch_factor,
        pin_memory=True,
        channels_last=True,
        compile_model=bool(wants_compile and allow_compile),
        steps_per_epoch_hint=steps_hint,
        tier_label=tier_label,
    )


def detect_hardware_profile(
    device: torch.device | str | None = None,
    *,
    base_batch_size: int = 8,
    base_steps_per_epoch: int = 2500,
) -> HardwareProfile:
    """Inspect the active CUDA/CPU/RAM environment and build a HardwareProfile."""
    cpus = os.cpu_count() or 2
    ram_gb = _detect_system_ram_gb()
    resolved = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return select_hardware_profile(
            device_name="CPU",
            vram_gb=0.0,
            compute_capability=(0, 0),
            cpu_count=cpus,
            has_cuda=False,
            base_batch_size=base_batch_size,
            base_steps_per_epoch=base_steps_per_epoch,
            allow_compile=False,
            system_ram_gb=ram_gb,
        )

    index = resolved.index if resolved.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    vram_gb = float(props.total_memory) / float(1024**3)
    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    return select_hardware_profile(
        device_name=props.name,
        vram_gb=vram_gb,
        compute_capability=(int(props.major), int(props.minor)),
        cpu_count=cpus,
        bf16_supported=bf16_ok,
        has_cuda=True,
        base_batch_size=base_batch_size,
        base_steps_per_epoch=base_steps_per_epoch,
        allow_compile=(sys.platform != "win32"),
        is_windows=(sys.platform == "win32"),
        system_ram_gb=ram_gb,
    )


def configure_cuda_backend(profile: HardwareProfile, deterministic: bool = False) -> None:
    """Apply TF32 and cuDNN autotuner settings corresponding to ``profile``."""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(profile.use_tf32)
    torch.backends.cudnn.allow_tf32 = bool(profile.use_tf32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if profile.use_tf32 else "highest")
    torch.backends.cudnn.benchmark = not deterministic
