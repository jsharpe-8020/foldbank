"""Shared Google Colab Pro+/Ultra runtime, Drive mount, checkpointing, and CU utilities."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

GPU_CU_PER_HOUR: dict[str, float] = {
    "H100": 18.0,
    "A100-SXM4-80GB": 7.5,
    "A100 80GB": 7.5,
    "A100-PCIE-80GB": 7.5,
    "A100-SXM4-40GB": 5.4,
    "A100 40GB": 5.4,
    "A100-PCIE-40GB": 5.4,
    "L4": 1.6,
    "T4": 1.2,
}


def is_colab_runtime() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def mount_google_drive(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive if running inside Google Colab."""
    if not is_colab_runtime():
        print("[colab] Not inside Google Colab; skipping Drive mount.")
        return False
    from google.colab import drive  # type: ignore

    if Path(mount_point, "MyDrive").exists():
        print(f"[colab] Drive already mounted at {mount_point}.")
        return True
    drive.mount(mount_point)
    print(f"[colab] Mounted Google Drive at {mount_point}.")
    return True


def unassign_colab_runtime(reason: str = "run complete") -> bool:
    """Flush Drive writes, then release Colab GPU runtime so idle CUs never burn."""
    if not is_colab_runtime():
        print(f"[colab] Skipping runtime.unassign() outside Colab ({reason}).")
        return False
    try:
        os.sync()
    except Exception:
        pass
    try:
        from google.colab import drive  # type: ignore

        if Path("/content/drive/MyDrive").exists():
            drive.flush_and_unmount()
            print("[colab] Flushed and unmounted Google Drive cleanly.")
    except Exception as exc:
        print(f"[colab] Warning: drive.flush_and_unmount() skipped/failed: {exc}")
    try:
        from google.colab import runtime  # type: ignore

        print(f"[colab] Calling google.colab.runtime.unassign() ({reason})...")
        sys.stdout.flush()
        runtime.unassign()
        return True
    except Exception as exc:
        print(f"[colab] Warning: runtime.unassign() failed: {exc}")
        return False


def detect_gpu_profile() -> dict[str, Any]:
    """Inspect active CUDA/MPS device and map honest Colab CU/hr rate."""
    try:
        import torch
    except ImportError:
        return {"device": "cpu", "cuda_available": False, "gpu_name": "CPU", "vram_gb": 0.0, "estimated_cu_per_hr": 0.0}

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        upper = gpu_name.upper()
        cu_rate = 7.5
        if "H100" in upper:
            cu_rate = GPU_CU_PER_HOUR["H100"]
        elif "A100" in upper:
            cu_rate = GPU_CU_PER_HOUR["A100 80GB"] if vram_gb >= 60.0 else GPU_CU_PER_HOUR["A100 40GB"]
        elif "L4" in upper:
            cu_rate = GPU_CU_PER_HOUR["L4"]
        elif "T4" in upper:
            cu_rate = GPU_CU_PER_HOUR["T4"]
        return {
            "device": "cuda",
            "cuda_available": True,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "estimated_cu_per_hr": cu_rate,
        }

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {"device": "mps", "cuda_available": False, "gpu_name": "Apple MPS", "vram_gb": 0.0, "estimated_cu_per_hr": 0.0}

    return {"device": "cpu", "cuda_available": False, "gpu_name": "CPU", "vram_gb": 0.0, "estimated_cu_per_hr": 0.0}


def find_latest_checkpoint(checkpoint_root: Path) -> Path | None:
    """Return highest-step `step_*.pt` checkpoint file if present."""
    if not checkpoint_root.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in checkpoint_root.iterdir():
        m = re.match(r"^step_(\d+)\.pt$", child.name)
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step = step
                best_path = child
    return best_path
