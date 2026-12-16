"""APPROXIMATE running distance, speed and heat map per track from the radar (pitch metres).

WARNING: the homography currently comes from hand-set, estimated points and a cumulative camera
transform (radar.py); metre values are APPROXIMATE and are labelled as such in reports and images.
Also, a "track" is not a player: when tracking breaks, the same player gets a new ID (there is no
identity matching). Per-player totals need a track -> player matching (future work).

Distance method:
  1. The projected foot point jitters from frame to frame (the bottom edge of the box moves 1-2 px;
     on the far side 1 px is ~0.3-0.5 m). Summing raw steps inflates the distance. The position is
     smoothed first with a median (5 frames), then with a centred moving average of `smooth_s`
     (default 1.0 s).
  2. A step whose speed exceeds `max_speed` (12 m/s, a little above the human limit) is not counted
     (homography jump or identity switch).
  3. A gap within a track (track lost, then returned with the same ID) longer than 0.5 s is not counted.

Heat map: time (s) in 1 m cells, Gaussian smoothing (sigma 1.5 m). The team heat map is summed
using the per-frame team (team_frames).

Usage:
    futbol-stats runs/<run>            # player_stats.csv, heatmap_teams.png, heatmap_tracks.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from futbol.io.sink import read_run_table
from futbol.colors import add_palette_arg, set_palette
from futbol.names import player_names

from futbol.radar import L, W, pitch_lines


def smooth_track(t: np.ndarray, xy: np.ndarray, fps: float, smooth_s: float = 1.0) -> np.ndarray:
    """Median (5 frames) + centred moving average. The window narrows at the edges."""
    from scipy.ndimage import median_filter

    n = len(xy)
    if n < 3:
        return xy.copy()
    out = np.c_[median_filter(xy[:, 0], size=min(5, n), mode="nearest"),
                median_filter(xy[:, 1], size=min(5, n), mode="nearest")]
    k = max(1, int(round(smooth_s * fps)))
    if k > 1:
        half = k // 2
        cs = np.vstack([np.zeros((1, 2)), np.cumsum(out, 0)])
        lo = np.clip(np.arange(n) - half, 0, n)
        hi = np.clip(np.arange(n) + half + 1, 0, n)
        out = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
    return out


def track_distance(t: np.ndarray, xy: np.ndarray, fps: float, smooth_s: float = 1.0,
                   max_speed: float = 12.0, max_gap_s: float = 0.5) -> dict[str, float]:
    """Approximate distance (m), duration (s) and highest smoothed speed (m/s) of one track."""
    o = np.argsort(t)
    t, xy = t[o], xy[o]
    # Split the track at gaps; each part is smoothed separately.
    breaks = np.where(np.diff(t) > max_gap_s)[0] + 1
    dist = dur = vmax = 0.0
    for seg_t, seg_xy in zip(np.split(t, breaks), np.split(xy, breaks)):
        if len(seg_t) < 2:
            continue
        s = smooth_track(seg_t, seg_xy, fps, smooth_s)
        step = np.linalg.norm(np.diff(s, axis=0), axis=1)
        dt = np.diff(seg_t)
        v = step / np.maximum(dt, 1e-6)
        ok = v <= max_speed
        dist += float(step[ok].sum())
        dur += float(seg_t[-1] - seg_t[0])
        if ok.any():
            vmax = max(vmax, float(v[ok].max()))
    return {"distance_m": dist, "duration_s": dur, "max_speed_ms": vmax}


def heatmap(xy: np.ndarray, weight: float, bins: float = 1.0, sigma_m: float = 1.5) -> np.ndarray:
    """Time heat map over the pitch (W/bins x L/bins), seconds."""
    from scipy.ndimage import gaussian_filter

    h, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=[int(W / bins), int(L / bins)],
                             range=[[0, W], [0, L]])
    return gaussian_filter(h * weight, sigma_m / bins)


def _draw_heat(cv2, h: np.ndarray, title: str, px_per_m: int = 6) -> np.ndarray:
    """Render the heat map with the pitch lines as a BGR image."""
    img = cv2.resize((255 * h / max(h.max(), 1e-9)).astype(np.uint8), (int(L * px_per_m), int(W * px_per_m)),
                     interpolation=cv2.INTER_CUBIC)
    col = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
    for ln in pitch_lines():
        cv2.polylines(col, [(ln * px_per_m).astype(np.int32)], False, (200, 200, 200), 1, cv2.LINE_AA)
    out = cv2.copyMakeBorder(col, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(out, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compute_stats(run_dir: str | Path, smooth_s: float = 1.0, min_track_s: float = 2.0,
                  images: bool = True, team_vote=None) -> dict[str, Any]:
    import cv2

    run_dir = Path(run_dir)
    rep = json.loads((run_dir / "report.json").read_text())
    fps = rep["source"]["fps"]
    radar = read_run_table(run_dir, "radar")
    if radar is None:
        raise SystemExit("radar table missing: run futbol-radar first")
    from futbol.overrides import apply_team_frames

    tf = None
    if team_vote is not None and team_vote.window_s > 0:     # opt-in: temporal vote on the labels (futbol.team_vote)
        from futbol.team_vote import team_frames_voted

        tf = team_frames_voted(run_dir, team_vote.window_s, team_vote.switch_share, team_vote.overlap_iou)
    if tf is None:
        tf = read_run_table(run_dir, "team_frames")
    tf = apply_team_frames(run_dir, tf)   # goalkeeper / referee lists -> "other"
    team_at = {(f, tid): tm for f, tid, tm in zip(tf["frame"], tf["track_id"], tf["team"])} if tf else {}

    tid = np.array(radar["track_id"])
    t = np.array(radar["t"])
    fr = np.array(radar["frame"])
    xy = np.c_[radar["px"], radar["py"]]
    inside = (xy[:, 0] >= -3) & (xy[:, 0] <= L + 3) & (xy[:, 1] >= -3) & (xy[:, 1] <= W + 3)
    from futbol.radar import excluded_track_ids

    inside &= ~np.isin(tid, list(excluded_track_ids(run_dir)))   # off-pitch officials (radar.py)

    names = player_names(run_dir)
    rows = []
    team_heat = {0: np.zeros((int(W), int(L))), 1: np.zeros((int(W), int(L)))}
    track_heats = []
    for i in np.unique(tid):
        m = (tid == i) & inside
        if m.sum() < 2:
            continue
        d = track_distance(t[m], xy[m], fps, smooth_s)
        # Majority only over frames with a known team: a frame where no colour could be taken (e.g. a yellow
        # referee shirt partly in a grass tone) has no team row.
        teams = [tm for tm in (team_at.get((f, int(i)), -1) for f in fr[m]) if tm >= 0]
        vals, cnt = np.unique(teams, return_counts=True) if teams else (np.array([-1]), np.array([1]))
        team = int(vals[np.argmax(cnt)])
        if d["duration_s"] < min_track_s:
            continue
        rows.append({"track_id": int(i), "player": names.get(int(i), f"track {int(i)}"), "team": {0: "A", 1: "B", 2: "other", -1: "?"}[team],
                     "duration_s": round(d["duration_s"], 1),
                     "distance_m_approx": round(d["distance_m"], 1),
                     "avg_speed_kmh_approx": round(3.6 * d["distance_m"] / max(d["duration_s"], 1e-6), 1),
                     "max_speed_kmh_approx": round(3.6 * d["max_speed_ms"], 1)})
        h = heatmap(xy[m], 1.0 / fps)
        if team in team_heat:
            team_heat[team] += h
        track_heats.append((d["duration_s"], int(i), team, h))

    rows.sort(key=lambda r: (r["team"], -r["duration_s"]))
    with open(run_dir / "player_stats.csv", "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(rows[0].keys()) if rows else ["track_id"])
        w.writeheader()
        w.writerows(rows)

    if images and rows:
        top = [_draw_heat(cv2, team_heat[k], f"Team {'AB'[k]} heat map (APPROXIMATE, homography estimate)")
               for k in (0, 1)]
        cv2.imwrite(str(run_dir / "heatmap_teams.png"), np.vstack(top))
        tiles = [_draw_heat(cv2, h, f"track {i} ({'AB?'[tm] if tm in (0, 1) else 'other'}), {dur:.0f} s", 3)
                 for dur, i, tm, h in sorted(track_heats, reverse=True)[:12]]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(str(run_dir / "heatmap_tracks.png"), grid)

    by_team: dict[str, list[float]] = {}
    for r in rows:
        if r["duration_s"] >= 20:
            by_team.setdefault(r["team"], []).append(r["distance_m_approx"] / r["duration_s"])
    summary = {"tracks": len(rows), "smooth_s": smooth_s,
               "m_per_s_median_by_team_tracks_20s_plus": {k: round(float(np.median(v)), 2) for k, v in by_team.items()},
               "note": "APPROXIMATE: homography estimate from hand-set points; a track is not a player"}
    (run_dir / "stats_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Approximate distance and heat map from the radar")
    p.add_argument("run", type=Path)
    p.add_argument("--smooth-s", type=float, default=1.0)
    p.add_argument("--config", type=Path, help="use the team_vote: block of this config (temporal vote on the "
                   "team labels; futbol.team_vote); without it the stored team_frames labels are used")
    add_palette_arg(p)
    a = p.parse_args(argv)
    set_palette(a.palette)
    vote = None
    if a.config:
        from futbol.config import Config

        vote = Config.load(a.config).team_vote
    print(json.dumps(compute_stats(a.run, a.smooth_s, team_vote=vote), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
