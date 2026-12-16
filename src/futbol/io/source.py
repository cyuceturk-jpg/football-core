"""Frame sources ("the frame source is abstracted").

The rest of the pipeline sees only the `FrameSource` interface. Today we read
from a file; a live camera (RTSP/PTZ) can be added later behind the same interface.

Frames are produced one at a time and released once consumed; the whole
90 minutes is never held in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

import av
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int          # frame number, starting at 0
    t: float            # timestamp in seconds (pts-based, robust to variable fps)
    image: np.ndarray   # HxWx3, uint8, RGB (at working resolution)


@dataclass(frozen=True)
class SourceInfo:
    width: int          # original width
    height: int         # original height
    work_width: int     # width of the produced frames
    work_height: int
    fps: float          # nominal fps (pts is used for timing)
    duration_s: float | None
    codec: str
    hwaccel: str | None


class FrameSource(Protocol):
    info: SourceInfo

    def __iter__(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


def _even(x: float) -> int:
    """Most encoders need even dimensions."""
    return max(2, int(round(x / 2)) * 2)


def _open_container(path: Path, hw) -> "av.container.InputContainer | None":
    """Open with a hardware decoder; None if the device cannot be used.

    `hwdevices_available()` lists the device types the FFmpeg build knows, not the devices the machine
    has. On a Linux machine without a usable GPU (a CI runner, a container) the PyAV wheel still lists
    `cuda`, and creating the device raises (e.g. PermissionError: Operation not permitted) even with
    allow_software_fallback. So the hardware path is probed by decoding one frame, and any FFmpeg or OS
    error means: use the software decoder.
    """
    if hw is None:
        container = av.open(str(path))
        container.streams.video[0].thread_type = "AUTO"
        return container
    try:
        container = av.open(str(path), hwaccel=hw)
    except (av.error.FFmpegError, OSError):
        return None
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"  # must be set before the codec opens (the probe below opens it)
        next(iter(container.decode(stream)), None)
        container.seek(0)
    except (av.error.FFmpegError, OSError):
        container.close()
        return None
    return container


class VideoFileSource:
    """Read frames from a file as a stream with PyAV.

    With hwaccel=True the VideoToolbox (Mac) or CUDA (NVDEC, NVIDIA) hardware
    decoder is tried; if it is not supported, it falls back to the software decoder.
    If work_width is given the frame is downscaled inside FFmpeg (swscale); this is
    both faster and lighter on memory than downscaling in numpy.
    """

    def __init__(
        self,
        path: str | Path,
        work_width: int | None = None,
        hwaccel: bool = True,
        start_s: float | None = None,
        max_seconds: float | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        hw = None
        hw_name = None
        if hwaccel:
            from futbol.device import select_hwaccel

            hw_name = select_hwaccel()
            if hw_name:
                from av.codec.hwaccel import HWAccel

                hw = HWAccel(hw_name, allow_software_fallback=True)

        self._container = _open_container(self.path, hw)
        if hw and self._container is None:
            # The hardware device could not be created (see _open_container): software decoding.
            hw = hw_name = None
            self._container = _open_container(self.path, None)
        self._stream = self._container.streams.video[0]

        w, h = self._stream.codec_context.width, self._stream.codec_context.height
        if work_width and work_width < w:
            ww, wh = _even(work_width), _even(h * work_width / w)
        else:
            ww, wh = w, h

        fps = float(self._stream.average_rate or self._stream.guessed_rate or 0) or 25.0
        duration = None
        if self._stream.duration is not None and self._stream.time_base is not None:
            duration = float(self._stream.duration * self._stream.time_base)
        elif self._container.duration is not None:
            duration = self._container.duration / 1_000_000

        self.info = SourceInfo(
            width=w, height=h, work_width=ww, work_height=wh, fps=fps,
            duration_s=duration, codec=self._stream.codec_context.name,
            hwaccel=hw_name if hw else None,
        )
        self._start_s = start_s
        self._max_seconds = max_seconds

    def __iter__(self) -> Iterator[Frame]:
        stream = self._stream
        t0: float | None = None
        if self._start_s:
            # Seeks to a keyframe; frames are then discarded until the requested time.
            self._container.seek(int(self._start_s / stream.time_base), stream=stream)

        index = 0
        resize = (self.info.work_width, self.info.work_height) != (self.info.width, self.info.height)
        for vf in self._container.decode(stream):
            if vf.pts is None:
                continue
            t = float(vf.pts * stream.time_base)
            if self._start_s and t < self._start_s:
                continue
            if t0 is None:
                t0 = t
            if self._max_seconds is not None and t - t0 >= self._max_seconds:
                break
            if resize:
                img = vf.to_ndarray(format="rgb24", width=self.info.work_width,
                                    height=self.info.work_height)
            else:
                img = vf.to_ndarray(format="rgb24")
            yield Frame(index=index, t=t, image=img)
            index += 1

    def close(self) -> None:
        self._container.close()

    def __enter__(self) -> "VideoFileSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
