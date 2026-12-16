"""Temporal voting on the per-frame team label of a track (for drawing and for the team statistics).

Why: when two players stand close their boxes overlap, the torso colour sample of one contains pixels of the
other, and both can be labelled with the same team for a moment (two "black" players, then one turns "white").
The `team_frames` table already holds a ±1 s rolling majority, but it counts the contaminated samples too.

Here the raw per-frame label is re-derived from the `appearance` colours with the team centres learned by the
run (`report.json`, team clusters; the same `assign` rule as the run), then, per track:
  1. a colour sample gets weight 0 if its box overlaps another box (IoU > `overlap_iou`) or if the colour is
     almost equally far from both team centres (the run's own "ambiguous" rule);
  2. the label is the weighted majority in a sliding window of ±`window_s`;
  3. hysteresis: the label changes only if the opposite label holds more than `switch_share` of the window.
Manual overrides (team_overrides, merge_tracks, goalkeeper / referee lists) are applied afterwards and keep priority.
Returns None (callers fall back to the stored `team_frames`) if the run has no appearance table or no team clusters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from futbol.io.sink import read_run_table
from futbol.team import _dist, assign


def team_centres(run_dir: str | Path) -> tuple[np.ndarray, np.ndarray | None, float, float] | None:
    """(team centres A, B; other centres; other_dist; ambiguous_margin) from the run's report.json, or None."""
    f = Path(run_dir) / "report.json"
    if not f.exists():
        return None
    team = json.loads(f.read_text()).get("team") or {}
    clusters = [np.array(c["center_Lab"], float) for c in team.get("clusters", [])]
    if len(clusters) < 2:
        return None
    centres = np.array(clusters[:2])
    if centres[1, 0] > centres[0, 0]:             # the lighter shirt is team A (futbol.team.fit_teams)
        centres = centres[::-1].copy()
    p = team.get("params", {})
    others = np.array(clusters[2:]) if p.get("use_other_clusters", True) and len(clusters) > 2 else None
    return centres, others, float(p.get("other_dist", 22.0)), float(p.get("ambiguous_margin", 16.0))


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box `a` (4,) with boxes `b` (N, 4), xyxy."""
    iw = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def max_iou(run_dir: str | Path) -> dict[tuple[int, int], float]:
    """{(frame, track_id): the largest IoU with any other box of the same frame} from the raw tracks table."""
    trk = read_run_table(run_dir, "tracks", raw=True)
    by_frame: dict[int, list[int]] = {}
    for k, f in enumerate(trk["frame"]):
        by_frame.setdefault(int(f), []).append(k)
    box = np.column_stack([trk[c] for c in ("x1", "y1", "x2", "y2")]).astype(float)
    ids = np.asarray(trk["track_id"], int)
    out: dict[tuple[int, int], float] = {}
    for f, ks in by_frame.items():
        for k in ks:
            others = [j for j in ks if j != k]
            out[(f, int(ids[k]))] = float(_iou(box[k], box[others]).max()) if others else 0.0
    return out


def vote_labels(t: np.ndarray, lab: np.ndarray, weight: np.ndarray, window_s: float = 1.0,
                switch_share: float = 0.7) -> np.ndarray:
    """Voted labels (0/1/2) for one track; t ascending. Weighted sliding-window majority with hysteresis."""
    n = len(lab)
    eye = np.eye(3)[lab] * weight[:, None]
    cum = np.vstack([np.zeros(3), np.cumsum(eye, 0)])
    lo, hi = np.searchsorted(t, t - window_s, "left"), np.searchsorted(t, t + window_s, "right")
    counts = cum[hi] - cum[lo]
    total = counts.sum(1)
    overall = eye.sum(0) if eye.sum() > 0 else np.bincount(lab, minlength=3).astype(float)
    cur = int(overall.argmax())                  # start from the track's own weighted majority
    out = np.empty(n, int)
    for k in range(n):
        if total[k] > 0:
            cand = int(counts[k].argmax())
            if cand != cur and counts[k, cand] / total[k] > switch_share:
                cur = cand
        out[k] = cur
    return out


def team_frames_voted(run_dir: str | Path, window_s: float = 1.0, switch_share: float = 0.7,
                      overlap_iou: float = 0.3) -> dict[str, list] | None:
    """A `team_frames`-shaped table ({t, frame, track_id, team}) with voted labels, overrides applied; or None."""
    from futbol.overrides import transform

    app = read_run_table(run_dir, "appearance", raw=True)
    cen = team_centres(run_dir)
    if not app or cen is None or window_s <= 0:
        return None
    centres, others, other_dist, margin = cen
    x = np.column_stack([app["L"], app["a"], app["b"]]).astype(float)
    raw = assign(x, centres, other_dist, others)
    dd = _dist(x, centres)
    ambiguous = (raw != 2) & (np.abs(dd[:, 0] - dd[:, 1]) < margin) if margin > 0 else np.zeros(len(raw), bool)
    iou = max_iou(run_dir)
    frame = np.asarray(app["frame"], int); tid = np.asarray(app["track_id"], int); t = np.asarray(app["t"], float)
    weight = np.array([0.0 if (ambiguous[k] or iou.get((int(frame[k]), int(tid[k])), 0.0) > overlap_iou) else 1.0
                       for k in range(len(raw))])
    team = np.empty(len(raw), int)
    for i in np.unique(tid):
        idx = np.flatnonzero(tid == i)
        idx = idx[np.argsort(t[idx], kind="stable")]
        team[idx] = vote_labels(t[idx], raw[idx], weight[idx], window_s, switch_share)
    d = {"t": t.tolist(), "frame": frame.tolist(), "track_id": tid.tolist(), "team": team.tolist()}
    return transform(run_dir, "team_frames", d)        # team_overrides and merge_tracks keep priority
