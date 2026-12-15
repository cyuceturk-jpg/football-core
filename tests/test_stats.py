"""stats.py: on a jittery track the smoothed distance is close to the truth, the raw sum is inflated; a jump is not counted."""
import numpy as np

from futbol.stats import heatmap, track_distance


def test_distance_with_jitter_close_to_truth():
    fps, n = 25.0, 500                                 # 20 s, a straight run at 3 m/s = 60 m
    t = np.arange(n) / fps
    true = np.c_[10 + 3.0 * t, np.full(n, 30.0)]
    noisy = true + np.random.default_rng(0).normal(0, 0.3, true.shape)   # ~0.3 m foot jitter
    raw = float(np.linalg.norm(np.diff(noisy, axis=0), axis=1).sum())
    med_only = track_distance(t, noisy, fps, smooth_s=0.0)["distance_m"]   # 5-frame median only
    sm = track_distance(t, noisy, fps, smooth_s=1.0)
    assert raw > 120 and med_only > 65                 # the raw sum is more than double, the median is not enough
    assert abs(sm["distance_m"] - 60) < 4 and abs(sm["duration_s"] - 19.96) < 0.01


def test_teleport_and_gap_not_counted():
    fps = 25.0
    t = np.r_[np.arange(50), np.arange(80, 130)] / fps          # 1.2 s gap
    xy = np.c_[np.r_[np.full(50, 10.0), np.full(50, 60.0)], np.full(100, 30.0)]
    d = track_distance(t, xy, fps)
    assert d["distance_m"] < 1e-6                               # the 50 m jump across the gap was not counted


def test_heatmap_total_time():
    xy = np.c_[np.full(250, 52.5), np.full(250, 34.0)]
    h = heatmap(xy, 1 / 25)
    assert abs(h.sum() - 10.0) < 0.05 and h.shape == (68, 105)
