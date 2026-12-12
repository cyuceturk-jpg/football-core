"""Ham kareler için sabit boyutlu halka tampon (docs/03: 2-4 sn).

Temas, sekme ve first touch gibi kısa olaylar geriye dönük birkaç saniyelik
kareye ihtiyaç duyar. Tampon dolunca en eski kare otomatik düşer, böylece
bellek kullanımı videonun uzunluğundan bağımsız ve sabittir.

Bellek hesabı (RGB, uint8):
    1280x720  ->  2.8 MB/kare  -> 50 fps x 3 sn = 150 kare ~ 0.4 GB
    1920x1080 ->  6.2 MB/kare  -> 150 kare ~ 0.9 GB
    3840x2160 -> 24.9 MB/kare  -> 150 kare ~ 3.7 GB  (8 GB M1'de olmaz)
Bu yüzden tampon çalışma çözünürlüğündeki kareleri tutar; tam çözünürlük
yalnızca gerektiğinde (top/ayak kırpıntısı) ayrıca alınacak.
"""

from __future__ import annotations

import warnings
from collections import deque
from typing import Iterator

from futbol.io.source import Frame


class RingBuffer:
    def __init__(self, seconds: float, fps: float, frame_bytes: int,
                 memory_budget_mb: float | None = None) -> None:
        capacity = max(1, int(round(seconds * fps)))
        if memory_budget_mb is not None:
            max_frames = max(1, int(memory_budget_mb * 1024 * 1024 // frame_bytes))
            if capacity > max_frames:
                warnings.warn(
                    f"Halka tampon {capacity} kare ({capacity * frame_bytes / 2**20:.0f} MB) "
                    f"istiyor ama bütçe {memory_budget_mb:.0f} MB; {max_frames} kareye "
                    f"({max_frames / fps:.2f} sn) düşürüldü.",
                    stacklevel=2,
                )
                capacity = max_frames
        self.capacity = capacity
        self.frame_bytes = frame_bytes
        self._frames: deque[Frame] = deque(maxlen=capacity)

    def push(self, frame: Frame) -> None:
        self._frames.append(frame)

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[Frame]:
        return iter(self._frames)

    def latest(self) -> Frame | None:
        return self._frames[-1] if self._frames else None

    def between(self, t_start: float, t_end: float) -> list[Frame]:
        """[t_start, t_end] aralığındaki tampondaki kareler."""
        return [f for f in self._frames if t_start <= f.t <= t_end]

    @property
    def nbytes(self) -> int:
        return len(self._frames) * self.frame_bytes
