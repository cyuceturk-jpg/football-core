"""Tracking stage: tracklets from player detections.

Licence: `trackers` (Roboflow) Apache-2.0, `supervision` MIT.

- "botsort" (default): has camera-motion compensation (CMC). Suitable for a
  rotating/zooming training camera and for broadcast footage. A camera transform
  from a panorama calibration could later be passed in as `cmc_transform`.
- "bytetrack": faster, enough for a fixed camera.

The ball is not tracked in this stage; ball selection and trajectory live in ball.py.
The foot point (bottom centre of the box) is written separately for projection onto the pitch.

If the frame filter (frame_filter.py) drops a frame, tracking does not run on it.
On the first valid frame after a dropped stretch the tracker is reset: boxes from before
the cut are never matched. Because `reset()` also resets the ID counter, the IDs are
shifted so that IDs on the two sides of a cut never collide.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.detect import PERSON
from futbol.io.source import Frame


def _track_roles(boxes: np.ndarray, p, min_iou: float = 0.3) -> list[str]:
    """Role per track box: the role of the most overlapping person detection in the same frame ("" = no role / no match).

    The tracker returns a Kalman-corrected box; the role comes from the model's class in that frame.
    """
    if p.role is None or not len(p) or not len(boxes):
        return [""] * len(boxes)
    from futbol.evaluate import iou_matrix

    m = iou_matrix(np.asarray(boxes, float), np.asarray(p.xyxy, float))
    best = m.argmax(1)
    return [str(p.role[j]) if m[i, j] >= min_iou else "" for i, j in enumerate(best)]


class TrackStage:
    name = "track"

    def __init__(self, fps: float, kind: str = "botsort", scale: tuple[float, float] = (1.0, 1.0),
                 lost_seconds: float = 1.5, high_conf: float = 0.35,
                 activation: float = 0.35) -> None:
        import supervision as sv
        import trackers

        self._sv = sv
        self.sx, self.sy = scale
        buf = max(1, int(round(lost_seconds * fps)))
        if kind == "botsort":
            self.tracker = trackers.BoTSORTTracker(lost_track_buffer=buf, frame_rate=fps,
                                                   track_activation_threshold=activation,
                                                   high_conf_det_threshold=high_conf)
        elif kind == "bytetrack":
            self.tracker = trackers.ByteTrackTracker(lost_track_buffer=buf, frame_rate=fps,
                                                     track_activation_threshold=activation,
                                                     high_conf_det_threshold=high_conf)
        else:
            raise ValueError("tracker must be 'botsort' or 'bytetrack'")
        self.kind = kind
        self._paused = False   # did the frame filter decide to drop the previous frame
        self._id_offset = 0
        self._next_id = 0      # largest ID issued so far + 1
        self.resets = 0

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        det = ctx.state.get("detections")
        if not ctx.state.get("frame_ok", True):
            self._paused = True
            ctx.state["tracks"] = []
            return {}
        if det is None:  # no detection on this frame (every_n > 1)
            return {}
        if self._paused:
            self.tracker.reset()
            self._id_offset = self._next_id
            self._paused = False
            self.resets += 1
        p = det.select(det.cls == PERSON)
        on_pitch = ctx.state.get("on_pitch")
        if on_pitch is not None:
            # Off-pitch people (bench, officials, spectators; pitch.py) are not tracked.
            p = p.select(on_pitch)
        # The tracker must work in the same coordinates as the working-resolution frame (for CMC).
        inv = np.array([self.sx, self.sy, self.sx, self.sy], np.float32)
        svd = self._sv.Detections(xyxy=p.xyxy / inv, confidence=p.conf,
                                  class_id=np.zeros(len(p), int))
        if self.kind == "botsort":
            out = self.tracker.update(svd, frame=frame.image, timestamp=frame.t)
        else:
            out = self.tracker.update(svd, timestamp=frame.t)

        rows = []
        if out.tracker_id is None:
            return {}
        boxes = out.xyxy * inv
        roles = _track_roles(boxes, p)
        for b, tid, s, role in zip(boxes, out.tracker_id, out.confidence, roles):
            if tid is None or tid < 0:
                continue
            tid = int(tid) + self._id_offset
            self._next_id = max(self._next_id, tid + 1)
            rows.append({
                "t": frame.t, "frame": frame.index, "track_id": tid, "conf": float(s),
                "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
                "foot_x": float((b[0] + b[2]) / 2), "foot_y": float(b[3]), "role": role,
            })
        ctx.state["tracks"] = rows
        return {"tracks": rows}
