"""Post-run preview: re-reads the video and draws the saved tables on it.

Why this is not a frame stage: ball selection, the "suspicious" decision (static candidate, penalty
spot) and possession filling are a WINDOW stage (ball.py); the result is only known once the window
closes. Team assignment is also a window stage (team.py). A preview that runs frame by frame cannot
see them. This module runs after the run is over, needs no model and is fast; when a drawing setting
changes it can be regenerated without re-running the model:

    futbol-render runs/<run>                 # runs/<run>/preview.mp4
    futbol-render runs/<run> --radar         # (if a homography exists) bird's-eye radar in the corner

Memory: the tables are loaded in window parts (part-XXXXX.parquet), one after another as the frames
advance; past frames are dropped. Even in a 90-minute run the whole table is not held in memory.

Drawing language (same as the legend in the corner):
  - Player box: team A blue, team B red, other (referee, keeper, coach) yellow,
    white if the team is not yet known. An off-pitch person (bench, official) is thin grey, with no ID.
  - Ball: detection = orange filled ring; possession fill = purple diamond (the ball is not visible,
    assumed "at the player's foot"); suspicious (static candidate, e.g. the penalty spot) = pale
    grey dashed ring and "?"; other, unselected ball candidates = small pale dot.
  - Dropped frame (frame filter): red border and the reason.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq

from futbol.colors import OUTLINE_HEX, REFEREE_HEX, KEEPER_HEX, hex_to_rgb, add_palette_arg, set_palette, team_rgb
from futbol.names import player_names, short
from futbol.overrides import transform

# Colours are RGB (frames are RGB; an RGB array is passed to OpenCV).
# Team colours come from futbol.colors (palette chosen with --palette); this is only the legend text.
TEAM_LABELS = {0: "team A", 1: "team B", 2: "referee", -2: "goalkeeper", -1: "team unknown"}
OFF_PITCH = (150, 150, 150)
BALL_DET = (255, 140, 0)
BALL_FILL = (200, 60, 255)
BALL_SUSP = (190, 190, 190)
PASS_COLORS = {"completed_pass": (60, 230, 120), "turnover": (255, 90, 40), "unclear": (200, 200, 200)}


class _TableCursor:
    """Loads the parts of a table in time order and groups them by frame.

    Each part is the ownership range of one window and the parts are in time order
    (stream/window.py). `get(frame)` loads parts up to the requested frame and drops
    the frames left behind.
    """

    def __init__(self, run_dir: Path, table: str) -> None:
        self.run_dir, self.table = run_dir, table
        self.parts = sorted(glob.glob(str(run_dir / table / "part-*.parquet")))
        self.by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.max_loaded = -1

    def get(self, frame: int) -> list[dict[str, Any]]:
        while self.max_loaded < frame and self.parts:
            d = transform(self.run_dir, self.table, pq.read_table(self.parts.pop(0)).to_pydict())   # merge / team lists
            for row in (dict(zip(d, v)) for v in zip(*d.values())):
                self.by_frame[row["frame"]].append(row)
                self.max_loaded = max(self.max_loaded, row["frame"])
            if not d:
                break
        for f in [f for f in self.by_frame if f < frame]:
            del self.by_frame[f]
        return self.by_frame.get(frame, [])


def _dashed_circle(cv2, img, c, r, color, thick=1, n=12):
    """Dashed circle: half of the n segments are drawn."""
    for i in range(0, n, 2):
        a0, a1 = 360 * i / n, 360 * (i + 1) / n
        cv2.ellipse(img, c, (r, r), 0, a0, a1, color, thick, cv2.LINE_AA)


def _diamond(cv2, img, c, r, color, thick=2):
    x, y = c
    pts = np.array([[x, y - r], [x + r, y], [x, y + r], [x - r, y]], np.int32)
    cv2.polylines(img, [pts], True, color, thick, cv2.LINE_AA)


def draw_ball(cv2, img, kind: str, c: tuple[int, int], r: int = 8) -> None:
    """Draw the ball marker. kind: detected | possession | suspicious | candidate."""
    if kind == "detected":
        cv2.circle(img, c, r + 1, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, c, r, BALL_DET, 2, cv2.LINE_AA)
        cv2.circle(img, c, 2, BALL_DET, -1, cv2.LINE_AA)
    elif kind == "possession":
        _diamond(cv2, img, c, r + 2, (0, 0, 0), 4)
        _diamond(cv2, img, c, r + 2, BALL_FILL, 2)
    elif kind == "suspicious":
        _dashed_circle(cv2, img, c, r, BALL_SUSP, 1)
        cv2.putText(img, "?", (c[0] + r, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BALL_SUSP, 1,
                    cv2.LINE_AA)
    else:  # unselected candidate
        cv2.circle(img, c, 3, BALL_SUSP, 1, cv2.LINE_AA)


def draw_legend(cv2, img, teams: bool, pitch: bool, passes: bool = False, origin=(10, 40)) -> None:
    """Semi-transparent legend box in the top-left corner."""
    rows: list[tuple[str, Any]] = [
        ("ball: detection", "detected"), ("ball: possession fill", "possession"),
        ("suspicious candidate (penalty spot etc.)", "suspicious"), ("unselected ball candidate", "candidate"),
    ]
    if teams:
        rows += [(TEAM_LABELS[0], team_rgb(0)), (TEAM_LABELS[1], team_rgb(1)), (TEAM_LABELS[2], hex_to_rgb(REFEREE_HEX)),
                 (TEAM_LABELS[-2], hex_to_rgb(KEEPER_HEX)), (TEAM_LABELS[-1], team_rgb(-1))]
    if pitch:
        rows.append(("off pitch (bench, official)", OFF_PITCH))
    if passes:
        rows += [("pass (experimental): completed", PASS_COLORS["completed_pass"]),
                 ("pass (experimental): turnover", PASS_COLORS["turnover"])]
    x0, y0 = origin
    lh, w = 17, 262
    h = lh * len(rows) + 8
    sub = img[y0:y0 + h, x0:x0 + w]
    img[y0:y0 + h, x0:x0 + w] = (sub * 0.45).astype(np.uint8)
    for i, (text, what) in enumerate(rows):
        cy = y0 + 4 + lh * i + lh // 2
        if isinstance(what, str):
            draw_ball(cv2, img, what, (x0 + 14, cy), r=5)
        else:
            cv2.rectangle(img, (x0 + 8, cy - 6), (x0 + 20, cy + 6), what, 2)
        cv2.putText(img, text, (x0 + 30, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                    cv2.LINE_AA)


def render_run(run_dir: str | Path, video: str | Path | None = None, out: str | Path | None = None,
               radar: bool = False) -> Path:
    """Draw the run's tables on the video and write `preview.mp4`."""
    import cv2

    from futbol.io.source import VideoFileSource

    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text())
    video = Path(video or report["video"])
    out = Path(out or run_dir / "preview.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    src_cfg = report["config"]["source"]
    clip = report.get("clip", {})

    cursors = {t: _TableCursor(run_dir, t) for t in
               ("tracks", "detections", "ball", "frame_quality", "team_frames", "pitch", "radar",
                "homography")}
    # Team assignment is per track (window stage); the whole track table is small and is read in one go.
    team_of: dict[int, int] = {}
    for p in sorted(glob.glob(str(run_dir / "teams" / "part-*.parquet"))):
        d = transform(run_dir, "teams", pq.read_table(p).to_pydict())
        for tid, team in zip(d["track_id"], d["team"]):
            team_of[int(tid)] = int(team)
    has_teams = bool(team_of)
    from futbol.radar import excluded_track_ids

    excluded = excluded_track_ids(run_dir)   # "referee" tracks found off the pitch by the homography
    names = {i: short(n) for i, n in player_names(run_dir).items()}
    has_pitch = bool(cursors["pitch"].parts)
    from futbol.radar import colour_roles
    from futbol.io.sink import read_run_table
    roles = colour_roles(run_dir)    # keeper / referee colour for "other" tracks
    # Pass events (passes.py, after the run; small table): the arrow, while the ball is on its way and until 1 s after.
    pass_events = []
    for p_ in sorted(glob.glob(str(run_dir / "passes" / "part-*.parquet"))):
        d = pq.read_table(p_).to_pydict()
        pass_events += [dict(zip(d, v)) for v in zip(*d.values())]
    radar_view = None
    if radar and cursors["radar"].parts:
        from futbol.radar import RadarView

        radar_view = RadarView()

    with VideoFileSource(video, work_width=src_cfg["work_width"], hwaccel=False,
                         start_s=clip.get("start_s"), max_seconds=clip.get("max_seconds")) as src:
        info = src.info
        sx, sy = info.width / info.work_width, info.height / info.work_height
        container = av.open(str(out), mode="w")
        stream = container.add_stream("libx264", rate=round(info.fps))
        stream.width, stream.height = info.work_width, info.work_height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "26", "preset": "veryfast"}

        def P(x: float, y: float) -> tuple[int, int]:
            return int(round(x / sx)), int(round(y / sy))

        for frame in src:
            f = frame.index
            img = np.ascontiguousarray(frame.image.copy())
            q = cursors["frame_quality"].get(f)
            ok = q[0]["ok"] if q else True

            # Off-pitch people: off-pitch detections from the pitch table (thin grey, no ID).
            for r in cursors["pitch"].get(f):
                if not r.get("on_pitch", True):
                    cv2.rectangle(img, P(r["x1"], r["y1"]), P(r["x2"], r["y2"]), OFF_PITCH, 1)

            # Team per frame (rolling majority inside the track); otherwise the per-track decision.
            team_now = {int(r["track_id"]): int(r["team"]) for r in cursors["team_frames"].get(f)}
            for r in cursors["tracks"].get(f):
                tid = int(r["track_id"])
                if tid in excluded:
                    cv2.rectangle(img, P(r["x1"], r["y1"]), P(r["x2"], r["y2"]), OFF_PITCH, 1)
                    continue
                team = team_now.get(tid, team_of.get(tid, -1))
                c = team_rgb(team if has_teams else -1, roles.get(tid, ""))
                p1, p2 = P(r["x1"], r["y1"]), P(r["x2"], r["y2"])
                cv2.rectangle(img, p1, p2, hex_to_rgb(OUTLINE_HEX), 4)    # dark edge: a white kit must stay visible
                cv2.rectangle(img, p1, p2, c, 2)
                cv2.putText(img, names.get(tid, str(tid)), (p1[0], p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, c, 1, cv2.LINE_AA)

            feet = {int(r["track_id"]): (r["foot_x"], r["foot_y"]) for r in cursors["tracks"].get(f)}
            shown = [e for e in pass_events if e["frame_start"] <= f <= e["frame_end"] + round(info.fps)]
            latest = max(shown, key=lambda e: e["frame_start"], default=None)
            for e in shown:
                a_ = feet.get(int(e["from_track"])) or ((e["from_x"], e["from_y"]) if e["from_x"] is not None else None)
                b_ = feet.get(int(e["to_track"])) or ((e["to_x"], e["to_y"]) if e["to_x"] is not None else None)
                if a_ is None or b_ is None:
                    continue
                col = PASS_COLORS.get(e["result"], PASS_COLORS["unclear"])
                pa_, pb_ = P(*a_), P(*b_)
                cv2.arrowedLine(img, pa_, pb_, (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.08)
                cv2.arrowedLine(img, pa_, pb_, col, 2, cv2.LINE_AA, tipLength=0.08)
                dist = e.get("distance_m_approx")
                who = [names.get(int(e[k]), str(e[k])) for k in ("from_track", "to_track")]
                label = f"{who[0]} > {who[1]}: " + ("pass" if e["result"] == "completed_pass" else "lost" if e["result"] == "turnover" else "?") + \
                    (f" ~{dist:.0f} m {e['length']}" if dist is not None else "")
                if e is not latest:  # when two arrows overlap the text is unreadable: only the latest pass is labelled
                    continue
                mid = ((pa_[0] + pb_[0]) // 2, (pa_[1] + pb_[1]) // 2 - 6)
                cv2.putText(img, label, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, label, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

            chosen = cursors["ball"].get(f)
            chosen_xy = [(b["x"], b["y"]) for b in chosen]
            for r in cursors["detections"].get(f):
                if r["cls"] != "ball" or r.get("weak"):
                    continue
                cx, cy = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
                if any(math.hypot(cx - x, cy - y) < 1.0 for x, y in chosen_xy):
                    continue
                draw_ball(cv2, img, "candidate", P(cx, cy))
            for b in chosen:
                kind = ("possession" if b["source"] == "possession"
                        else "suspicious" if b["suspicious"] else "detected")
                draw_ball(cv2, img, kind, P(b["x"], b["y"]))

            if radar_view is not None:
                hrow = cursors["homography"].get(f)
                if hrow:
                    Hm = np.array([[hrow[0][f"h{i}{j}"] for j in range(3)] for i in range(3)])
                    radar_view.draw_lines_on_frame(cv2, img, Hm, sx, sy)
                radar_view.draw_inset(cv2, img, cursors["radar"].get(f), {**team_of, **team_now}, roles)

            cv2.putText(img, f"{frame.t:7.2f}s  #{f}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            draw_legend(cv2, img, teams=has_teams, pitch=has_pitch, passes=bool(pass_events))
            if not ok:
                h, w = img.shape[:2]
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), (255, 0, 0), 12)
                why = q[0].get("failed", "") if q else ""
                label = f"DROPPED: {why}" if why else "DROPPED"
                cv2.rectangle(img, (w - 30 - 13 * len(label), h - 50), (w - 10, h - 14), (255, 0, 0), -1)
                cv2.putText(img, label, (w - 22 - 13 * len(label), h - 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2, cv2.LINE_AA)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build a preview video from the run tables (no model)")
    p.add_argument("run", type=Path)
    p.add_argument("--video", type=Path, help="use this video instead of the path in report.json")
    p.add_argument("--out", type=Path)
    p.add_argument("--radar", action="store_true", help="bird's-eye radar in the corner (needs the radar table)")
    add_palette_arg(p)
    a = p.parse_args(argv)
    set_palette(a.palette)
    print(render_run(a.run, a.video, a.out, radar=a.radar))


if __name__ == "__main__":
    main()
