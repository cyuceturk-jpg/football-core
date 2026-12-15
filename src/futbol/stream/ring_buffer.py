"""Fixed-size ring buffer for raw frames (2-4 s).

Short events such as a touch, a bounce or a first touch need a few seconds of
frames looking back. When the buffer is full the oldest frame drops out automatically, so
memory use is constant and independent of the video length.

Memory budget (RGB, uint8):
    1280x720  ->  2.8 MB/frame  -> 50 fps x 3 s = 150 frames ~ 0.4 GB
    1920x1080 ->  6.2 MB/frame  -> 150 frames ~ 0.9 GB
    3840x2160 -> 24.9 MB/frame  -> 150 frames ~ 3.7 GB  (not possible on an 8 GB M1)
So the buffer holds frames at working resolution; the full resolution
is fetched separately only when needed (ball/foot crops).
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
                    f"Ring buffer wants {capacity} frames ({capacity * frame_bytes / 2**20:.0f} MB) "
                    f"but the budget is {memory_budget_mb:.0f} MB; reduced to {max_frames} frames "
                    f"({max_frames / fps:.2f} s).",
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
        """Frames in the buffer within [t_start, t_end]."""
        return [f for f in self._frames if t_start <= f.t <= t_end]

    @property
    def nbytes(self) -> int:
        return len(self._frames) * self.frame_bytes
