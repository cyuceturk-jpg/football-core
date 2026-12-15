"""Visual check: a preview video with the detection and tracking boxes drawn on it.

Looking at it is the fastest answer to "where does it break".
Written at working resolution (small file). Writing the preview costs extra time,
so turn it off when measuring speed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np

from futbol.detect import BALL
from futbol.io.source import Frame


def _color(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


class PreviewStage:
    name = "preview"

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int],
                 scale: tuple[float, float]) -> None:
        import cv2

        self._cv2 = cv2
        self.sx, self.sy = scale
        self._out = av.open(str(path), mode="w")
        self._stream = self._out.add_stream("libx264", rate=round(fps))
        self._stream.width, self._stream.height = size
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": "26", "preset": "veryfast"}

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        cv2 = self._cv2
        img = np.ascontiguousarray(frame.image.copy())
        for r in ctx.state.get("tracks") or []:
            p1 = (int(r["x1"] / self.sx), int(r["y1"] / self.sy))
            p2 = (int(r["x2"] / self.sx), int(r["y2"] / self.sy))
            c = _color(r["track_id"])
            cv2.rectangle(img, p1, p2, c, 2)
            cv2.putText(img, str(r["track_id"]), (p1[0], p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, c, 1, cv2.LINE_AA)
        det = ctx.state.get("detections")
        if det is not None:
            for b in det.xyxy[det.cls == BALL]:
                cx, cy = int((b[0] + b[2]) / 2 / self.sx), int((b[1] + b[3]) / 2 / self.sy)
                cv2.circle(img, (cx, cy), 8, (255, 255, 0), 2)
        cv2.putText(img, f"{frame.t:7.2f}s  #{frame.index}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if not ctx.state.get("frame_ok", True):
            # The frame filter excluded this frame from the statistics: red border + reason.
            h, w = img.shape[:2]
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (255, 0, 0), 12)
            why = ", ".join(ctx.state.get("frame_failed") or [])
            label = f"DROPPED: {why}" if why else "DROPPED"
            cv2.rectangle(img, (0, 34), (22 + 15 * len(label), 70), (255, 0, 0), -1)
            cv2.putText(img, label, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                        cv2.LINE_AA)
        for packet in self._stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            self._out.mux(packet)
        return {}

    def close(self) -> None:
        for packet in self._stream.encode():
            self._out.mux(packet)
        self._out.close()
