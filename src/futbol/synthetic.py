"""Test ve ölçüm için sentetik video üretimi.

Gerçek klip olmadan hattı uçtan uca denemeye yarar: yeşil zemin üzerinde
hareket eden bir "top" ve birkaç "oyuncu" çizer. Gerçek değerler bilindiği
için ileride kalibrasyon/takip testlerinde de kullanılabilir (docs/02, madde 8).
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np


def make_video(path: str | Path, seconds: float = 5.0, fps: int = 25,
               width: int = 640, height: int = 360, codec: str = "libx264") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * fps))
    rng = np.random.default_rng(0)
    players = rng.uniform([0, 0], [width, height], size=(6, 2))
    vel = rng.uniform(-3, 3, size=(6, 2))

    with av.open(str(path), mode="w") as out:
        stream = out.add_stream(codec, rate=fps)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        for i in range(n):
            img = np.zeros((height, width, 3), np.uint8)
            img[:] = (40, 140, 60)
            players = (players + vel) % [width, height]
            for x, y in players.astype(int):
                img[max(0, y - 12):y + 12, max(0, x - 5):x + 5] = (220, 30, 30)
            bx = int((i * 7) % width)
            by = int(height / 2 + 60 * np.sin(i / 10))
            img[max(0, by - 3):by + 3, max(0, bx - 3):bx + 3] = (255, 255, 255)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path
