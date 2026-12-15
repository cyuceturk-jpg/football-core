"""Static ball candidate (penalty spot) rule and camera-motion compensation."""

import math

import numpy as np

from futbol.ball import BallPossessionStage
from futbol.camera import CameraMotionStage, compose
from futbol.pipeline import Context, TableWindow
from futbol.stream.window import Window

FPS = 25
FR = list(range(60))


def _window(balls, pan_px=0.0, players=None):
    """balls: {frame: [(x, y), ...]}. The camera shifts the image pan_px to the left every frame."""
    t = lambda f: f / FPS  # noqa: E731
    tables = {
        "frames": [{"t": t(f), "frame": f} for f in FR],
        "frame_quality": [{"t": t(f), "frame": f, "ok": True} for f in FR],
        "camera": [{"t": t(f), "frame": f, "a": 1.0, "b": 0.0, "tx": -pan_px if f else 0.0,
                    "c": 0.0, "d": 1.0, "ty": 0.0, "inliers": 1.0, "reset": f == 0} for f in FR],
        "detections": [{"t": t(f), "frame": f, "cls": "ball", "conf": 0.6 - 0.1 * k,
                        "x1": x - 4, "y1": y - 4, "x2": x + 4, "y2": y + 4}
                       for f, bs in balls.items() for k, (x, y) in enumerate(bs)],
        "tracks": [{"t": t(f), "frame": f, "track_id": i, "foot_x": fx, "foot_y": fy,
                    "x1": fx - 10, "y1": fy - 50, "x2": fx + 10, "y2": fy}
                   for f, ps in (players or {}).items() for i, fx, fy in ps],
    }
    w = Window(index=0, start=0.0, end=math.inf, commit_start=-math.inf, commit_end=math.inf)
    return TableWindow(window=w, tables=tables)


def _run(tw):
    st = BallPossessionStage()
    rows = {r["frame"]: r for r in st.process(tw, Context(ring=None))["ball"]}
    return rows, st.summary(len(FR))


def test_spot_that_only_moves_with_camera_is_suspicious():
    # The camera pans left: a fixed point moves 3 px left in the image every frame.
    rows, s = _run(_window({f: [(500 - 3 * f, 400)] for f in FR}, pan_px=3.0))
    assert all(r["suspicious"] and r["owner"] == -1 for r in rows.values())
    assert s["suspicious_frames"] == 60 and s["detected_frames"] == 0
    # With a fixed camera the same image shift is real movement.
    rows, _ = _run(_window({f: [(500 - 3 * f, 400)] for f in FR}, pan_px=0.0))
    assert not any(r["suspicious"] for r in rows.values())


def test_moving_candidate_preferred_over_static_spot():
    balls = {f: [(300, 400), (600 + 5 * f, 500)] for f in FR}  # the spot has the higher confidence (0.6)
    rows, s = _run(_window(balls))
    assert all(r["x"] > 590 and not r["suspicious"] for r in rows.values())
    assert s["preferred_moving_frames"] == 60


def test_ball_that_arrived_moving_then_stopped_is_never_suspicious():
    # The ball rolls for 20 frames and stops (for a free kick); then stays put for 40 frames.
    balls = {f: [(300 + 10 * min(f, 20), 400)] for f in FR}
    rows, _ = _run(_window(balls))
    assert not any(r["suspicious"] for r in rows.values())


def test_real_ball_passing_over_spot_does_not_unflag_spot():
    balls = {f: [(300, 400)] for f in FR}
    for f in range(20, 40):                                     # a real ball passes over the spot
        balls[f].append((100 + 20 * (f - 20), 400))
    rows, _ = _run(_window(balls))
    assert rows[5]["suspicious"] and rows[50]["suspicious"]
    assert not rows[25]["suspicious"]                           # the moving ball is chosen at that time


def test_camera_stage_recovers_pan():
    rng = np.random.default_rng(1)
    base = (rng.integers(0, 255, (400, 800, 3))).astype(np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (7, 7), 2)

    class F:
        def __init__(self, img, i):
            self.image, self.index, self.t = img, i, i / FPS

    st = CameraMotionStage(scale=(1.0, 1.0), width=400)
    ctx = Context(ring=None)
    st.process(F(np.ascontiguousarray(base[:, 0:640]), 0), ctx)
    row = st.process(F(np.ascontiguousarray(base[:, 6:646]), 1), ctx)["camera"][0]
    assert row["tx"] == np.float64(row["tx"]) and abs(row["tx"] + 6) < 0.5   # the content shifted 6 px to the left
    assert abs(row["a"] - 1) < 0.01 and not row["reset"]
    m = compose((1, 0, 2, 0, 1, 0), (1, 0, 3, 0, 1, 0))
    assert m[2] == 5


def test_rarely_seen_candidate_is_not_suspicious():
    # No decision can be made about a candidate seen for a frame or two (could be a ball in the air).
    rows, s = _run(_window({10: [(500, 400)], 11: [(500, 400)]}))
    assert not rows[10]["suspicious"] and s["suspicious_frames"] == 0
    rows, s = _run(_window({f: [(500, 400)] for f in (10, 11, 12)}))
    assert rows[10]["suspicious"] and s["suspicious_frames"] == 3
