import numpy as np

from futbol.config import Config
from futbol.smoothing import smooth_tracks


def _line(n=50, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    f = np.arange(n)
    x = 0.2 * f + rng.normal(0, noise, n)            # 5 m/s at 25 fps plus jitter
    y = 10 + rng.normal(0, noise, n)
    return f, x, y


def _xy(rows, tid=1):
    pts = sorted((f, x, y) for f, lst in rows.items() for i, x, y in lst if i == tid)
    return np.array([p[0] for p in pts]), np.array([[p[1], p[2]] for p in pts])


def test_smoothing_reduces_jitter_but_keeps_the_motion():
    f, x, y = _line()
    raw = smooth_tracks(f, [1] * len(f), x, y, 25, window_s=0.0, fill_gap=0)
    sm = smooth_tracks(f, [1] * len(f), x, y, 25, window_s=0.36, fill_gap=5)
    _, r = _xy(raw); _, s = _xy(sm)
    rough = lambda a: np.abs(np.diff(a, 2, axis=0)).mean()
    assert rough(s) < 0.4 * rough(r)
    true = np.column_stack([0.2 * f, np.full(len(f), 10.0)])
    assert np.abs(s - true).mean() < np.abs(r - true).mean()      # closer to the true path, edges included
    assert np.abs(s[:3] - true[:3]).max() < 0.9 and np.abs(s[-3:] - true[-3:]).max() < 0.9   # 3 sigma: no padding pull at the ends


def test_window_zero_keeps_raw_positions():
    f, x, y = _line(20)
    rows = smooth_tracks(f, [1] * 20, x, y, 25, window_s=0.0)
    _, p = _xy(rows)
    assert np.allclose(p[:, 0], x) and np.allclose(p[:, 1], y)


def test_short_gaps_are_filled_and_long_gaps_are_not_bridged():
    f = np.array(list(range(0, 10)) + list(range(14, 24)) + list(range(40, 50)))   # gaps of 4 and 16 frames
    x = 0.2 * f; y = np.zeros(len(f))
    rows = smooth_tracks(f, [1] * len(f), x, y, 25, window_s=0.0, fill_gap=5)
    frames = set(rows)
    assert set(range(10, 14)) <= frames                    # the 4-frame gap is filled
    assert not frames & set(range(24, 40))                 # the 16-frame gap is not
    _, p = _xy(rows)
    assert np.allclose(p[:, 0], 0.2 * np.array(sorted(frames)))      # linear fill is on the line


def test_tracks_are_independent_and_short_tracks_survive():
    f = np.concatenate([np.arange(30), np.arange(2)])
    ids = [1] * 30 + [2] * 2
    x = np.concatenate([0.2 * np.arange(30), [50.0, 50.1]]); y = np.zeros(32)
    rows = smooth_tracks(f, ids, x, y, 25, window_s=0.4)
    assert len(_xy(rows, 1)[0]) == 30 and len(_xy(rows, 2)[0]) == 2
    assert np.allclose(_xy(rows, 2)[1][:, 0], [50.0, 50.1])             # too short to smooth: unchanged


def test_viz_config_defaults_and_loading():
    v = Config().viz
    assert (v.smooth_s, v.fill_gap_frames, v.ball_smooth_s) == (0.35, 5, 0.0)
    assert Config.load("configs/default.yaml").viz == v and Config.load("configs/panorama.yaml").viz == v
