"""Frame filter: dropping stands / close-up frames and resetting tracking."""

import numpy as np
import pytest

from futbol.detect import BALL, PERSON, DetectionStage, Detections
from futbol.frame_filter import FrameFilterStage, evaluate, green_ratio
from futbol.io.sink import ParquetSink
from futbol.io.source import VideoFileSource
from futbol.pipeline import Pipeline
from futbol.preview import PreviewStage
from futbol.synthetic import make_video
from futbol.track import TrackStage

P = dict(green_min=0.45, height_max=0.20, person_min=8, min_passed=3)


def test_green_ratio_grass_vs_stand():
    grass = np.zeros((180, 320, 3), np.uint8)
    grass[:] = (40, 140, 60)
    stand = np.full((180, 320, 3), 120, np.uint8)       # grey stands
    half = grass.copy()
    half[:90] = 120
    assert green_ratio(grass) > 0.99
    assert green_ratio(stand) < 0.01
    assert green_ratio(half) == pytest.approx(0.5, abs=0.03)


def test_evaluate_wide_shot_passes_close_up_fails():
    wide = np.full(20, 0.05)                             # 20 people, height 5% of the frame
    ok, failed, h = evaluate(0.6, wide, **P)
    assert ok and failed == [] and h == pytest.approx(0.05)

    bench = np.full(9, 0.5)                              # bench: 9 large people, no green
    ok, failed, _ = evaluate(0.01, bench, **P)
    assert not ok and failed == ["green", "height"]

    ok, failed, _ = evaluate(0.2, np.array([]), **P)     # nobody: all three checks fail
    assert not ok and failed == ["green", "height", "persons"]


def test_min_passed_one_only_drops_when_all_fail():
    bench = np.full(9, 0.5)
    assert evaluate(0.01, bench, **{**P, "min_passed": 1})[0]          # the person count passed
    assert not evaluate(0.01, np.array([]), **{**P, "min_passed": 1})[0]
    with pytest.raises(ValueError):
        FrameFilterStage(25, 360, min_passed=0)


class CutDetector:
    """0-1 s and 2-3 s: two small players (wide angle). 1-2 s: close-up (large boxes)."""

    def __init__(self):
        self.i = 0

    def detect(self, image):
        i, self.i = self.i, self.i + 1
        if 25 <= i < 50:
            xyxy = np.array([[20, 10, 120, 170], [150, 20, 250, 175]], np.float32)
        else:
            x = 20 + i * 1.0
            xyxy = np.array([[x, 40, x + 8, 60], [x + 100, 90, x + 108, 110]], np.float32)  # height 11%
        b = np.array([[200, 150, 204, 154]], np.float32)
        return Detections(np.vstack([xyxy, b]), np.array([0.9, 0.85, 0.5], np.float32),
                          np.array([PERSON, PERSON, BALL]))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("v") / "clip.mp4", seconds=3.0, fps=25)


@pytest.mark.parametrize("kind", ["bytetrack", "botsort"])
def test_close_up_dropped_and_tracker_restarts(clip, tmp_path, kind):
    with VideoFileSource(clip, work_width=320, hwaccel=False) as src:
        info = src.info
        scale = (info.width / info.work_width, info.height / info.work_height)
        filt = FrameFilterStage(info.fps, info.height, **{**P, "person_min": 2})
        track = TrackStage(info.fps, kind=kind, scale=scale)
        stages = [DetectionStage(CutDetector(), scale=scale), filt, track,
                  PreviewStage(tmp_path / "preview.mp4", info.fps,
                               (info.work_width, info.work_height), scale)]
        sink = ParquetSink(tmp_path / "run")
        Pipeline(src, sink, frame_stages=stages, window_length_s=1.5, window_step_s=1.0).run()

    q = sink.read("frame_quality").to_pydict()
    dropped = {f for f, ok in zip(q["frame"], q["ok"]) if not ok}
    assert dropped == set(range(25, 50))
    assert set(q["segment"][i] for i in range(75) if q["ok"][i]) == {0, 1}

    tr = sink.read("tracks").to_pydict()
    assert not dropped & set(tr["frame"])                 # no tracking on a dropped frame
    before = {t for f, t in zip(tr["frame"], tr["track_id"]) if f < 25}
    after = {t for f, t in zip(tr["frame"], tr["track_id"]) if f >= 50}
    assert len(before) == 2 and len(after) == 2
    assert not before & after                             # no ID clash after the reset
    assert track.resets == 1

    s = filt.summary()
    assert s["dropped_frames"] == 25 and s["dropped_s"] == pytest.approx(1.0)
    assert s["dropped_ranges_s"] == [[1.0, 2.0]]
    assert s["fail_counts"]["height"] == 25 and s["valid_segments"] == 2
    assert (tmp_path / "preview.mp4").stat().st_size > 0


def test_bench_runs_end_to_end_with_all_stages(tmp_path, monkeypatch):
    """Smoke test: bench runs end to end with all stages on (fake detector) and writes a report."""
    from futbol import bench, detect
    from futbol.config import Config

    class _Fake:
        def __init__(self, *a, **k):
            self.inner = CutDetector()

        def detect(self, image):
            return self.inner.detect(image)

    monkeypatch.setattr(detect, "RFDETRDetector", _Fake)
    clip = make_video(tmp_path / "c.mp4", seconds=3.0, fps=25)
    cfg = Config()
    cfg.output.dir = str(tmp_path / "runs")
    cfg.source.work_width = 320
    cfg.frame_filter.person_min = 2
    r = bench.run_bench(clip, cfg, preview=True)
    assert r["frame_filter"]["dropped_frames"] == 25
    assert r["tracker_resets"] == 1 and "ball" in r and "camera" in r["stage_s"]
    # The preview is drawn from the tables after the run (render.py); the file must have been written.
    from pathlib import Path
    assert (Path(r["run_dir"]) / "preview.mp4").stat().st_size > 0
    assert r["clip"] == {"start_s": None, "max_seconds": None}
