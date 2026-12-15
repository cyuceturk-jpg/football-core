"""Off-pitch filtering: green pitch mask + near touchline.

In a broadcast the bench, officials in the technical area, camera operators, ball boys and
the crowd in the stands are also detected as "persons" (the COCO model only knows "person").
They must not enter tracking and statistics. Until a calibration (homography) exists, two
cheap image cues are used:

  1. Green pitch mask: HSV grass green on a downscaled frame (same hue range as
     frame_filter), closing/opening, largest component, inner holes (players, lines) filled.
     If the strip right below a person's feet is not grass (dugout floor, stands, concrete)
     the person is off the pitch.
  2. Near touchline: between the pitch and the dugout there is usually a strip of grass
     (technical area, where the assistant referee runs); the green mask alone cannot separate
     the people there. Horizontal lines are found with a Hough transform on white line pixels
     (local brightness difference, top-hat). The lowest line that has grass both above and
     below and covers at least 40% of the frame width counts as the "near touchline" (below the
     edge of a dugout roof is not grass; penalty-area lines stay short). A person whose feet are
     more than `line_margin x box height` below this line is off the pitch.

The assistant referee runs just outside the line (measured: feet ~0.3-0.4 box heights below it);
`line_margin` (0.6) keeps them inside, and team clustering labels them "other".
A coach on the edge of the technical area near the line may also stay inside; their colour
should also make them "other" (team.py). People on the bench and officials are ~1 box height
or more further down.

Nothing is deleted: the `pitch` table gets `on_pitch` and a reason for every person detection;
only on-pitch people are given to the tracker (track.py, `ctx.state['on_pitch']`).
Once a homography exists, pitch coordinates can give an exact boundary.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.detect import PERSON
from futbol.frame_filter import grass_mask
from futbol.io.source import Frame


def field_mask(image: np.ndarray, width: int = 640) -> tuple[np.ndarray, np.ndarray, float]:
    """From an RGB frame return (pitch mask, V channel, downscale ratio). Mask is 0/1, uint8."""
    import cv2

    h, w = image.shape[:2]
    k = w / width
    small = cv2.resize(image, (width, int(round(h / k))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2]
    g = grass_mask(hsv).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n <= 1:
        return np.zeros_like(g), v, k
    g = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    # Fill inner holes: non-grass components that do not touch the border (player, line, ball).
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(1 - g)
    if n2 > 1:
        x, y, ww, hh2 = st2[:, 0], st2[:, 1], st2[:, 2], st2[:, 3]
        H, W = g.shape
        interior = (x > 0) & (y > 0) & (x + ww < W) & (y + hh2 < H)
        interior[0] = False
        g = np.maximum(g, interior[lab2].astype(np.uint8))
    return g, v, k


def find_touchline(mask: np.ndarray, v: np.ndarray, min_cover: float = 0.4,
                   lower_half: bool = True) -> tuple[float, float] | None:
    """Near touchline: (slope, y at x=0) in mask pixels; None if not found."""
    import cv2

    H, W = mask.shape
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    white = ((th > 30) & (cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8)
    segs = cv2.HoughLinesP(white * 255, 1, np.pi / 360, 40, minLineLength=W // 10, maxLineGap=15)
    if segs is None:
        return None
    cands = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        if x2 == x1:
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) > 0.36:                      # steeper than ~20 degrees: not a touchline
            continue
        ym = (y1 + y2) / 2
        if lower_half and ym < H / 2:
            continue
        xm = int((x1 + x2) / 2)
        # Both sides of a real touchline are grass; below a dugout roof / board edge is not.
        ya, yb = int(round(ym - 5)), int(round(ym + 5))
        if ya < 0 or yb >= H or not (mask[ya, xm] and mask[yb, xm]):
            continue
        cands.append((m, y1 - m * x1, min(x1, x2), max(x1, x2)))
    if not cands:
        return None
    # Group segments lying on the same line (by y at the midpoint) and compute their coverage.
    groups: list[list[tuple]] = []
    for c in sorted(cands, key=lambda c: c[1] + c[0] * W / 2):
        yc = c[1] + c[0] * W / 2
        if groups and abs(yc - (groups[-1][-1][1] + groups[-1][-1][0] * W / 2)) <= 6:
            groups[-1].append(c)
        else:
            groups.append([c])
    best = None
    for g in groups:
        xs = np.zeros(W, bool)
        for _, _, a, b in g:
            xs[int(a):int(b) + 1] = True
        if xs.mean() < min_cover:
            continue
        # Line fit weighted by length (segment end points).
        pts = np.array([[a, m * a + b0] for m, b0, a, b in g] + [[b, m * b + b0] for m, b0, a, b in g])
        wts = np.array([b - a for _, _, a, b in g] * 2, float)
        mm, bb = np.polyfit(pts[:, 0], pts[:, 1], 1, w=wts)
        yc = bb + mm * W / 2
        if best is None or yc > best[1] + best[0] * W / 2:   # the lowest one
            best = (float(mm), float(bb))
    return best


def classify(boxes: np.ndarray, mask: np.ndarray, k: float, line: tuple[float, float] | None,
             line_margin: float = 0.6, band: float = 0.15, min_green: float = 0.3
             ) -> tuple[np.ndarray, list[str]]:
    """Return (on pitch?, reason) for person boxes (original pixels).

    k: original pixel / mask pixel. Reason: "" (inside), "green" (not grass below the feet),
    "line" (outside the near touchline).
    """
    H, W = mask.shape
    on = np.ones(len(boxes), bool)
    why = [""] * len(boxes)
    for i, (x1, y1, x2, y2) in enumerate(boxes / k):
        bh = max(1.0, y2 - y1)
        xa, xb = int(max(0, x1)), int(min(W, max(x1 + 1, x2)))
        ya, yb = int(min(H - 1, y2)), int(min(H, y2 + max(2.0, band * bh)))
        if yb <= ya:                         # feet below the frame: look at the last rows above
            ya, yb = H - 2, H
        strip = mask[ya:yb, xa:xb]
        if strip.size and strip.mean() < min_green:
            on[i], why[i] = False, "green"
            continue
        if line is not None:
            m, b = line
            fx = (x1 + x2) / 2
            if y2 > m * fx + b + line_margin * bh:
                on[i], why[i] = False, "line"
    return on, why


class PitchStage:
    """Runs after the frame filter and before tracking. Writes `ctx.state['on_pitch']` (in person order)."""
    name = "pitch"

    def __init__(self, scale: tuple[float, float] = (1.0, 1.0), width: int = 640,
                 line_margin: float = 0.6, use_touchline: bool = True) -> None:
        self.sx = scale[0]              # working -> original pixel
        self.width = width
        self.line_margin = line_margin
        self.use_touchline = use_touchline
        self.frames = 0
        self.persons = 0
        self.off = {"green": 0, "line": 0}
        self.line_frames = 0

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        det = ctx.state.get("detections")
        ctx.state["on_pitch"] = None
        if det is None or not ctx.state.get("frame_ok", True):
            return {}
        boxes = det.xyxy[det.cls == PERSON]
        # Detections are in original pixels, the frame at working resolution: the mask scale is relative to the original.
        mask, v, k_work = field_mask(frame.image, self.width)
        k = k_work * self.sx
        line = find_touchline(mask, v) if self.use_touchline else None
        on, why = classify(boxes, mask, k, line, self.line_margin)
        ctx.state["on_pitch"] = on
        self.frames += 1
        self.persons += len(on)
        self.line_frames += line is not None
        for w in why:
            if w:
                self.off[w] += 1
        rows = [{"t": frame.t, "frame": frame.index, "x1": float(b[0]), "y1": float(b[1]),
                 "x2": float(b[2]), "y2": float(b[3]), "on_pitch": bool(o), "reason": w}
                for b, o, w in zip(boxes, on, why)]
        line_row = {"t": frame.t, "frame": frame.index, "green": round(float(mask.mean()), 4),
                    "line_found": line is not None,
                    # Line in original pixels: y = slope * x + intercept
                    "line_slope": line[0] if line else None,
                    "line_intercept": line[1] * k if line else None}
        return {"pitch": rows, "pitch_frame": [line_row]}

    def summary(self) -> dict[str, Any]:
        n = max(1, self.persons)
        return {"frames": self.frames, "persons": self.persons,
                "off_pitch": sum(self.off.values()), "off_by_reason": self.off,
                "off_ratio": round(sum(self.off.values()) / n, 4),
                "touchline_found_ratio": round(self.line_frames / max(1, self.frames), 4),
                "line_margin": self.line_margin}
