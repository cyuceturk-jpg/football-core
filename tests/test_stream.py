import math
import warnings

import numpy as np
import pytest

from futbol.io.sink import ParquetSink
from futbol.io.source import Frame, VideoFileSource
from futbol.pipeline import Pipeline
from futbol.stream.ring_buffer import RingBuffer
from futbol.stream.window import SlidingWindower
from futbol.synthetic import make_video


def _run_windower(times, length=30.0, step=25.0):
    w = SlidingWindower(length, step, t0=times[0])
    windows = []
    for t in times:
        windows.extend(w.push({"t": t}))
    windows.extend(w.flush())
    return windows


@pytest.mark.parametrize("duration,fps", [(0.5, 25), (30.0, 25), (100.0, 25), (61.3, 50)])
def test_every_timestamp_owned_exactly_once(duration, fps):
    times = [i / fps for i in range(int(duration * fps))]
    windows = _run_windower(times)
    owned = [r["t"] for w in windows for r in w.records if w.owns(r["t"])]
    assert sorted(owned) == times  # nothing lost, nothing doubled


def test_windows_overlap_and_have_expected_span():
    times = [i / 25 for i in range(int(80 * 25))]
    windows = _run_windower(times)
    assert [w.start for w in windows] == [0.0, 25.0, 50.0]
    # overlap: window 1 also sees the last 5 seconds of window 0
    w1_times = [r["t"] for r in windows[1].records]
    assert min(w1_times) == pytest.approx(25.0)
    assert max(w1_times) < 55.0
    assert windows[0].commit_start == -math.inf and windows[-1].commit_end == math.inf


def test_windower_memory_is_bounded():
    w = SlidingWindower(30.0, 25.0)
    peak = 0
    for i in range(int(600 * 25)):  # 10 minutes
        list(w.push({"t": i / 25}))
        peak = max(peak, len(w))
    assert peak <= 30 * 25 + 1


def test_ring_buffer_capacity_and_budget():
    img = np.zeros((10, 10, 3), np.uint8)
    rb = RingBuffer(seconds=2.0, fps=25, frame_bytes=img.nbytes)
    for i in range(200):
        rb.push(Frame(i, i / 25, img))
    assert len(rb) == 50 and rb.latest().index == 199
    assert [f.index for f in rb.between(7.5, 7.6)] == [188, 189, 190]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rb4k = RingBuffer(seconds=3.0, fps=50, frame_bytes=3840 * 2160 * 3, memory_budget_mb=1500)
    assert rb4k.capacity < 150 and caught


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("v") / "clip.mp4", seconds=4.0, fps=25)


@pytest.mark.parametrize("hwaccel", [False, True])
def test_video_source_reads_all_frames(clip, hwaccel):
    with VideoFileSource(clip, hwaccel=hwaccel) as src:
        frames = list(src)
        assert src.info.width == 640 and src.info.height == 360
    assert len(frames) == 100
    assert frames[0].image.shape == (360, 640, 3)
    ts = [f.t for f in frames]
    assert ts == sorted(ts)


def test_video_source_falls_back_to_software_when_hw_device_fails(clip, monkeypatch):
    """Linux CI runners list `cuda` but cannot create the device (PermissionError: Operation not permitted)."""
    import av
    import futbol.device
    import futbol.io.source as source

    monkeypatch.setattr(futbol.device, "select_hwaccel", lambda: "cuda")
    real_open = source.av.open

    def open_failing(path, *args, hwaccel=None, **kwargs):
        if hwaccel is not None:
            raise av.error.PermissionError(1, "Operation not permitted")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(source.av, "open", open_failing)
    with VideoFileSource(clip, hwaccel=True) as src:
        assert src.info.hwaccel is None
        assert len(list(src)) == 100


def test_video_source_downscale_and_limit(clip):
    with VideoFileSource(clip, work_width=320, hwaccel=False, max_seconds=2.0) as src:
        frames = list(src)
    assert frames[0].image.shape == (180, 320, 3)
    assert len(frames) == 50


def test_pipeline_end_to_end_writes_each_frame_once(clip, tmp_path):
    with VideoFileSource(clip, hwaccel=False) as src:
        sink = ParquetSink(tmp_path / "run")
        # a small window so that several windows and an overlap occur
        stats = Pipeline(src, sink, window_length_s=1.5, window_step_s=1.0).run()
    table = sink.read("frames").to_pydict()
    assert stats.frames == 100
    assert sorted(table["frame"]) == list(range(100))
    assert stats.windows >= 4
