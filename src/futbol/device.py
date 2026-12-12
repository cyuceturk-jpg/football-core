"""Hesaplama cihazı seçimi: tek yer burası (docs/04, taşınabilirlik kuralı).

Sıra: cuda (bulut NVIDIA) > mps (Apple Silicon) > cpu.
PyTorch kurulu değilse "cpu" döner; böylece model gerektirmeyen
aşamalar torch olmadan da çalışır.
"""

from __future__ import annotations

import os


def select_device(prefer: str | None = None) -> str:
    """Kullanılacak cihaz adını döndürür ("cuda", "mps" veya "cpu").

    `prefer` verilirse (ya da FUTBOL_DEVICE ortam değişkeni) ve o cihaz
    kullanılabilirse o seçilir.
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
    """Video donanım çözücü türü: Mac'te videotoolbox, NVIDIA'da cuda."""
    try:
        from av.codec.hwaccel import hwdevices_available
    except ImportError:
        return None
    devices = hwdevices_available()
    for candidate in ("cuda", "videotoolbox"):
        if candidate in devices:
            return candidate
    return None
