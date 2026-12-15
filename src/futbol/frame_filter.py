"""Frame filter: removes frames that are not live play from the statistics.

A broadcast contains crowd shots, close-ups (a player, the bench), replays or another
window shown on screen. These distort run, pass and tracking statistics. Three cheap
checks are made on each frame:

  1. green ratio  : fraction of the frame that is grass green (HSV hue range)  >= green_min
  2. player size  : median person box height / frame height <= height_max
  3. person count : >= person_min

A frame is "valid" if it passes at least `min_passed` checks. The default is 3 (all):
in measurements 1 ("drop only if all three fail") missed a bench close-up and
flipped its decision on and off 44 times.

Tracking does not run on dropped frames; on the first valid frame after a dropped
stretch the tracker is reset (track.py). The thresholds were measured on the project clips.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.detect import PERSON
from futbol.io.source import Frame

CHECKS = ("green", "height", "persons")

# OpenCV HSV: hue 0-180. Grass is ~35-80; kept wide (shadow, yellowish grass, artificial turf).
_HUE_LO, _HUE_HI, _SAT_MIN, _VAL_MIN = 30, 90, 40, 40


def grass_mask(hsv: np.ndarray) -> np.ndarray:
    """Boolean mask of grass-green pixels in an OpenCV HSV array (last axis H,S,V).

    The frame filter, the pitch mask (pitch.py) and the shirt colour (team.py) use the same threshold.
    """
    return ((hsv[..., 0] >= _HUE_LO) & (hsv[..., 0] <= _HUE_HI) & (hsv[..., 1] >= _SAT_MIN)
            & (hsv[..., 2] >= _VAL_MIN))


def green_ratio(image: np.ndarray, size: tuple[int, int] = (160, 90)) -> float:
    """Fraction of grass-green pixels in an RGB frame (on a downscaled frame, ~0.2 ms)."""
    import cv2

    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return float(grass_mask(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)).mean())


def evaluate(green: float, heights: np.ndarray, *, green_min: float, height_max: float,
             person_min: int, min_passed: int) -> tuple[bool, list[str], float]:
    """Apply the three checks. Returns (valid, failed checks, median height).

    `heights` are person box heights / frame height. With no people the height
    check fails too (in a close-up the model usually finds nobody).
    """
    med_h = float(np.median(heights)) if len(heights) else 0.0
    passed = {
        "green": green >= green_min,
        "height": len(heights) > 0 and med_h <= height_max,
        "persons": len(heights) >= person_min,
    }
    failed = [c for c in CHECKS if not passed[c]]
    return len(CHECKS) - len(failed) >= min_passed, failed, med_h


class FrameFilterStage:
    """Runs after detection and before tracking. Writes `ctx.state['frame_ok']`."""
    name = "frame_filter"

    def __init__(self, fps: float, frame_height: int, green_min: float = 0.45,
                 height_max: float = 0.20, person_min: int = 8, min_passed: int = 3) -> None:
        if not 1 <= min_passed <= len(CHECKS):
            raise ValueError("min_passed must be between 1 and 3")
        self.fps = fps
        self.frame_height = frame_height  # original pixels (same as the detection coordinates)
        self.params = dict(green_min=green_min, height_max=height_max,
                           person_min=person_min, min_passed=min_passed)
        self._ok: bool | None = None      # decision for the previous frame (None: no frame yet)
        self.segment = -1                 # valid-segment counter; increases at each new valid segment
        self.frames = 0
        self.dropped = 0
        self.fail_counts = {c: 0 for c in CHECKS}
        self.dropped_ranges: list[list[float]] = []  # [start s, end s]

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        det = ctx.state.get("detections")
        self.frames += 1
        if det is None:
            # No detection on this frame (every_n > 1): keep the previous decision.
            ok = self._ok is not False
            ctx.state["frame_ok"] = ok
            if not ok:
                self._count_drop(frame, [])
            return {}

        green = green_ratio(frame.image)
        boxes = det.xyxy[det.cls == PERSON]
        heights = (boxes[:, 3] - boxes[:, 1]) / self.frame_height
        ok, failed, med_h = evaluate(green, heights, **self.params)

        if ok and self._ok is not True:
            self.segment += 1
        self._ok = ok
        ctx.state["frame_ok"] = ok
        ctx.state["frame_failed"] = failed
        if not ok:
            self._count_drop(frame, failed)

        return {"frame_quality": [{
            "t": frame.t, "frame": frame.index, "ok": ok, "segment": self.segment if ok else -1,
            "green": round(green, 4), "persons": int(len(heights)), "height": round(med_h, 4),
            "failed": ",".join(failed),
        }]}

    def _count_drop(self, frame: Frame, failed: list[str]) -> None:
        self.dropped += 1
        for c in failed:
            self.fail_counts[c] += 1
        end = frame.t + 1.0 / self.fps
        if self.dropped_ranges and abs(self.dropped_ranges[-1][1] - frame.t) < 0.5 / self.fps:
            self.dropped_ranges[-1][1] = end
        else:
            self.dropped_ranges.append([frame.t, end])

    def summary(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "frames": self.frames,
            "dropped_frames": self.dropped,
            "dropped_s": round(self.dropped / self.fps, 2),
            "dropped_ratio": round(self.dropped / self.frames, 4) if self.frames else 0.0,
            "fail_counts": self.fail_counts,
            "dropped_ranges_s": [[round(a, 2), round(b, 2)] for a, b in self.dropped_ranges],
            "valid_segments": self.segment + 1,
        }
