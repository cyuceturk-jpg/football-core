"""Who really touched the ball: proximity in the image + change in the ball's velocity.

Problem (seen while reviewing by eye: "those two players are not involved in the ball"):
possession (ball.py) looks at the FOOT point nearest to the ball in the image. A ball flying
through the air that lined up with the foot of a player behind it produced a false touch (and a
false pass); head and chest touches were never seen because they are far from the foot. A real
touch changes the ball's direction or speed; a ball passing over carries on at the same speed.

Rules (velocity is camera-motion compensated, pixels/frame, thresholds for 1080p):
  1. Proximity: if the ball is within `body_ratio` x height of a player's box, that frame belongs
     to that player (head, chest); otherwise the foot-proximity owner from the ball table stays.
  2. Kink: if the velocity difference between the ball's arrival and departure is large
     (>= `min_dv` and `rel_dv` times the faster one) and a player is within `kink_ratio` x height
     of that point, that player touched it (even if the ball was not detected on the touch frame).
     Gravity changes velocity slowly; it stays below this threshold.
  3. Fly-by: if the ball moves fast during a short (< `short_s`) proximity spell and there is no
     kink belonging to that player, there was no touch.
"""

from __future__ import annotations

import math
from typing import Any

Vec = tuple[float, float]


def warp(p: Vec, f0: int, f1: int, cams: dict[int, tuple]) -> Vec:
    """Carry a point in frame f0 to frame f1 using the camera motion."""
    x, y = p
    for f in range(f0 + 1, f1 + 1):
        if f in cams:
            a, b, tx, c, d, ty = cams[f]
            x, y = a * x + b * y + tx, c * x + d * y + ty
    return x, y


def velocity(det: dict[int, Vec], cams: dict, f_from: int, f_to: int) -> Vec | None:
    """Mean velocity from the first and last detection in [f_from, f_to]; needs at least 2 frames between them."""
    fs = [f for f in range(f_from, f_to + 1) if f in det]
    if len(fs) < 2 or fs[-1] - fs[0] < 2:
        return None
    x0, y0 = warp(det[fs[0]], fs[0], fs[-1], cams)
    x1, y1 = det[fs[-1]]
    n = fs[-1] - fs[0]
    return (x1 - x0) / n, (y1 - y0) / n


def box_distance(p: Vec, box: tuple[float, float, float, float]) -> float:
    """Distance from the point to the box in units of box height (0 if inside)."""
    x, y = p
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - x, 0.0, x - x2), max(y1 - y, 0.0, y - y2)) / max(1.0, y2 - y1)


def nearest_body(p: Vec, boxes: dict[int, tuple], ratio: float) -> int:
    """Nearest player whose box is within `ratio` x height of the point (ties: the nearer foot); -1 if none."""
    best, key = -1, None
    for i, b in boxes.items():
        d = box_distance(p, b)
        if d <= ratio:
            k = (d, math.hypot((b[0] + b[2]) / 2 - p[0], b[3] - p[1]) / max(1.0, b[3] - b[1]))
            if key is None or k < key:
                best, key = i, k
    return best


def find_kinks(det: dict[int, Vec], cams: dict, boxes: dict[int, dict[int, tuple]], fps: float,
               kink_ratio: float = 0.6, min_dv: float = 7.0, rel_dv: float = 0.55,
               max_gap_s: float = 0.6, scale: float = 1.0) -> list[dict[str, int]]:
    """Rule 2: [{frame, owner}] in frame order. `frame` is the detection frame the touch is assigned to."""
    win = max(3, int(round(0.24 * fps)))
    gap = int(round(max_gap_s * fps))
    found = []
    for f in sorted(det):
        vin = velocity(det, cams, f - win, f)
        nxt = next((g for g in range(f + 1, f + gap + 1) if g in det), None)
        if vin is None or nxt is None:
            continue
        vout = velocity(det, cams, nxt, nxt + win)
        if vout is None:
            continue
        dv = math.dist(vin, vout)
        fast = max(math.hypot(*vin), math.hypot(*vout))
        if dv >= max(min_dv * scale, rel_dv * fast):
            found.append((dv / max(fast, 1e-6), f, nxt))
    done: list[int] = []
    out = []
    for _, f, nxt in sorted(found, reverse=True):      # sharpest kink first
        if any(abs(f - g) <= win for g in done):
            continue
        # The touch lies between f and nxt: of the two end detections take the one nearer a player.
        best = None
        for g in (f, nxt):
            i = nearest_body(det[g], boxes.get(g, {}), kink_ratio)
            if i >= 0:
                d = box_distance(det[g], boxes[g][i])
                if best is None or d < best[0]:
                    best = (d, i, g)
        if best is None:
            continue
        done.append(f)
        out.append({"frame": best[2], "owner": best[1]})
    return sorted(out, key=lambda k: k["frame"])


def touch_owners(frames: list[int], owners: list[int], det: dict[int, Vec],
                 boxes: dict[int, dict[int, tuple]], kinks: list[dict[str, int]],
                 body_ratio: float = 0.2) -> list[int]:
    """Rules 1 and 2: the player touching per frame (-1 if none). `owners` are the owners from the ball table."""
    out = []
    for f, o in zip(frames, owners):
        if f in det:
            near = nearest_body(det[f], boxes.get(f, {}), body_ratio)
            o = near if near >= 0 else o
        out.append(o)
    idx = {f: k for k, f in enumerate(frames)}
    for kink in kinks:
        for h in (kink["frame"], kink["frame"] + 1):
            if h in idx:
                out[idx[h]] = kink["owner"]
    return out


def is_flyby(spell: dict[str, Any], det: dict[int, Vec], cams: dict, kinks: list[dict[str, int]],
             fps: float, short_s: float = 0.4, min_speed: float = 6.0, scale: float = 1.0) -> bool:
    """Rule 3: did the ball pass this player at speed without a kink belonging to them?"""
    a, b = spell["start"], spell["end"]
    if (b - a + 1) / fps >= short_s:
        return False
    win = max(3, int(round(0.24 * fps)))
    v = velocity(det, cams, a, b + win)
    if v is None or math.hypot(*v) < min_speed * scale:
        return False
    return not any(k["owner"] == spell["owner"] and a - win <= k["frame"] <= b + win for k in kinks)
