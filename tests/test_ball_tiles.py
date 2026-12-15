"""Ball possession gap filling and tiled detection."""

import math

import numpy as np
import pytest

from futbol.ball import BallPossessionStage
from futbol.detect import BALL, PERSON, Detections, TiledDetector, _nms
from futbol.pipeline import Context, TableWindow
from futbol.stream.window import Window

FPS = 25


def _window(frames, balls, players, bad=(), start=0.0, end=math.inf, commit_end=math.inf):
    """frames: list of frames; balls: {frame: (x, y)}; players: {frame: [(id, foot_x, foot_y)]}."""
    t = lambda f: f / FPS  # noqa: E731
    tables = {
        "frames": [{"t": t(f), "frame": f} for f in frames],
        "frame_quality": [{"t": t(f), "frame": f, "ok": f not in bad} for f in frames],
        "detections": [{"t": t(f), "frame": f, "cls": "ball", "conf": 0.5,
                        "x1": x - 3, "y1": y - 3, "x2": x + 3, "y2": y + 3}
                       for f, (x, y) in balls.items() if f in frames],
        "tracks": [{"t": t(f), "frame": f, "track_id": i, "foot_x": fx, "foot_y": fy,
                    "x1": fx - 10, "y1": fy - 50, "x2": fx + 10, "y2": fy}
                   for f, ps in players.items() if f in frames for i, fx, fy in ps],
    }
    w = Window(index=0, start=start, end=end, commit_start=-math.inf if start == 0 else start,
               commit_end=commit_end)
    return TableWindow(window=w, tables=tables)


def _ctx():
    return Context(ring=None)


def _run(stage, tw, ctx=None):
    out = stage.process(tw, ctx or _ctx())["ball"]
    return {r["frame"]: r for r in out}


FR = list(range(40))
P5 = {f: [(5, 100 + f, 100), (7, 400, 300)] for f in FR}   # player 5 dribbles the ball


def test_gap_filled_when_same_player_before_and_after():
    balls = {f: (102 + f, 98) for f in FR if not 10 <= f < 30}  # 0.8 s lost
    rows = _run(BallPossessionStage(max_gap_s=2.5), _window(FR, balls, P5))
    assert all(rows[f]["source"] == "possession" and rows[f]["owner"] == 5 for f in range(10, 30))
    assert rows[15]["x"] == pytest.approx(115)                  # the player's foot point
    assert rows[9]["source"] == "detected" and rows[9]["owner"] == 5


def test_no_fill_for_other_player_long_gap_or_dropped_frame():
    balls = {f: (102 + f, 98) for f in FR if f < 10}
    balls.update({f: (400, 298) for f in FR if f >= 30})       # the ball reappears at player 7
    assert set(_run(BallPossessionStage(), _window(FR, balls, P5))) == set(FR) - set(range(10, 30))

    balls = {f: (102 + f, 98) for f in FR if not 10 <= f < 30}
    rows = _run(BallPossessionStage(max_gap_s=0.5), _window(FR, balls, P5))
    assert not any(r["source"] == "possession" for r in rows.values())

    rows = _run(BallPossessionStage(), _window(FR, balls, P5, bad={20}))
    assert not any(r["source"] == "possession" for r in rows.values())


def test_far_ball_has_no_owner():
    rows = _run(BallPossessionStage(near_ratio=1.0), _window(FR, {0: (250, 100)}, P5))
    assert rows[0]["owner"] == -1


def test_gap_across_window_boundary_uses_carried_anchor():
    stage, ctx = BallPossessionStage(), _ctx()
    balls = {f: (102 + f, 98) for f in FR if not 15 <= f < 25}
    # Window 0: sees frames 0-19, owns 0-14 (ownership end = frame 15).
    _run(stage, _window(list(range(20)), balls, P5, commit_end=15 / FPS), ctx)
    # Window 1: starts at frame 15; cannot see the start of the gap (frame 14), the anchor is carried.
    rows = _run(stage, _window(list(range(15, 40)), balls, P5, start=15 / FPS), ctx)
    assert all(rows[f]["source"] == "possession" for f in range(15, 25))


def test_max_gap_must_fit_in_window_overlap():
    with pytest.raises(ValueError):
        BallPossessionStage(max_gap_s=5.0, window_overlap_s=5.0)


class WhiteBoxDetector:
    """Returns the box of the white region in the image as a 'person'."""

    def detect(self, image):
        ys, xs = np.where(image[..., 0] > 200)
        if not len(xs):
            return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, "<U6"))
        b = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
        return Detections(b, np.array([0.9], np.float32), np.array([PERSON]))


def test_tiled_detector_maps_back_and_dedupes():
    img = np.zeros((360, 640, 3), np.uint8)
    img[40:60, 300:310] = 255                                  # small player in the upper half
    det = TiledDetector(WhiteBoxDetector(), rows=(0.0, 0.5), cols=3, overlap=0.2)
    tiles = det.tiles(640, 360)
    assert tiles[0][0] == 0 and tiles[-1][2] == 640 and all(t[3] == 180 for t in tiles)
    d = det.detect(img)
    assert len(d) == 1                                         # whole frame + tile: one box
    np.testing.assert_allclose(d.xyxy[0], [300, 40, 310, 60])


def test_nms_suppresses_contained_box():
    xyxy = np.array([[0, 0, 10, 20], [1, 1, 9, 12], [50, 50, 60, 70]], np.float32)
    keep = _nms(xyxy, np.array([0.9, 0.6, 0.8], np.float32), 0.5)
    assert sorted(keep.tolist()) == [0, 2]
    assert BALL == "ball"


class CountingDetector(WhiteBoxDetector):
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return super().detect(image)


def test_tiled_detector_every_n_runs_tiles_on_alternate_frames():
    img = np.zeros((360, 640, 3), np.uint8)
    img[40:60, 300:310] = 255
    base = CountingDetector()
    det = TiledDetector(base, rows=(0.0, 0.5), cols=3, every_n=2)
    calls = []
    for _ in range(4):
        before = base.calls
        assert len(det.detect(img)) == 1
        calls.append(base.calls - before)
    assert calls == [4, 1, 4, 1]                                # whole frame + 3 tiles, then the whole frame only


def test_tiled_detector_auto_band_starts_at_grass_top():
    img = np.zeros((360, 640, 3), np.uint8)
    img[:] = (90, 90, 90)                                      # stands (grey)
    img[120:] = (40, 140, 50)                                  # grass starts at 1/3 of the frame
    det = TiledDetector(CountingDetector(), rows=(0.0, 0.35), cols=2, auto_band=True)
    top, bottom = det.band(img)
    assert abs(top - (1 / 3 - 0.08)) < 0.03 and abs(bottom - top - 0.35) < 1e-9
    gray = np.full((360, 640, 3), 90, np.uint8)                # no grass: fall back to the fixed band
    assert det.band(gray) == (0.0, 0.35)
