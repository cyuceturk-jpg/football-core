"""Compute device selection: the single place for it (portability rule).

Order: cuda (cloud NVIDIA) > mps (Apple Silicon) > cpu.
If PyTorch is not installed it returns "cpu", so stages that need no model
also run without torch.
"""

from __future__ import annotations

import os


def select_device(prefer: str | None = None) -> str:
    """Return the device name to use ("cuda", "mps" or "cpu").

    If `prefer` (or the FUTBOL_DEVICE environment variable) is given and that
    device is available, it is chosen.
    """
    prefer = prefer or os.environ.get("FUTBOL_DEVICE")
    try:
        import torch
    except ImportError:
        return "cpu"

    available = ["cpu"]
    if torch.backends.mps.is_available():
        available.insert(0, "mps")
    if torch.cuda.is_available():
        available.insert(0, "cuda")

    if prefer and prefer in available:
        return prefer
    return available[0]


def select_hwaccel() -> str | None:
    """Hardware video decoder type: videotoolbox on Mac, cuda on NVIDIA."""
    try:
        from av.codec.hwaccel import hwdevices_available
    except ImportError:
        return None
    devices = hwdevices_available()
    for candidate in ("cuda", "videotoolbox"):
        if candidate in devices:
            return candidate
    return None
