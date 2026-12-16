"""Temporal smoothing of radar positions for DRAWING only.

Per-frame homography positions jitter by a few tens of centimetres, which makes markers shake in an
animation. `smooth_tracks` smooths each track over a short window (Savitzky-Golay, which keeps the
real motion of a sprint better than a plain moving average and handles the ends of a track by
fitting the polynomial to the nearest window instead of padding) and fills short gaps linearly.

Statistics (distance, speed, sprints, passes) read the raw radar table and never use this module.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.signal import savgol_filter


def _odd_window(window_s: float, fps: float, n: int, polyorder: int) -> int:
    """Window length in frames: odd, at least polyorder + 2, at most the segment length (0 = cannot smooth)."""
    w = max(int(round(window_s * fps)), polyorder + 2)
    w += 1 - w % 2
    if w > n:
        w = n - (1 - n % 2)          # largest odd number <= n
    return w if w >= polyorder + 2 else 0


def smooth_segment(xy: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay over one gap-free (N, 2) segment; unchanged if it is too short."""
    if window < polyorder + 2 or window > len(xy):
        return xy
    return savgol_filter(xy, window, polyorder, axis=0, mode="interp")


def smooth_tracks(frames, ids, x, y, fps: float, window_s: float = 0.35, fill_gap: int = 5,
                  polyorder: int = 2) -> dict[int, list[tuple[int, float, float]]]:
    """Smoothed positions as {frame: [(track_id, x, y), ...]}.

    A track is split where more than `fill_gap` frames are missing; inside a part the missing frames
    (at most `fill_gap` in a row) are filled by linear interpolation, then the whole part is smoothed.
    window_s <= 0 keeps the raw positions (gaps are still filled). The raw frames are never dropped.
    """
    rows: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    per_id: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for f, i, px, py in zip(frames, ids, x, y):
        per_id[int(i)].append((int(f), float(px), float(py)))
    for tid, pts in per_id.items():
        pts.sort()
        f = np.array([p[0] for p in pts])
        xy = np.array([[p[1], p[2]] for p in pts])
        cut = np.flatnonzero(np.diff(f) - 1 > fill_gap) + 1
        for fs, ps in zip(np.split(f, cut), np.split(xy, cut)):
            full = np.arange(fs[0], fs[-1] + 1)
            dense = np.column_stack([np.interp(full, fs, ps[:, 0]), np.interp(full, fs, ps[:, 1])])
            if window_s > 0:
                dense = smooth_segment(dense, _odd_window(window_s, fps, len(full), polyorder), polyorder)
            for fr, (px, py) in zip(full, dense):
                rows[int(fr)].append((tid, float(px), float(py)))
    return rows
