"""README demo: preview (left) + bird's-eye radar (right) side by side, a short GIF (and optionally an MP4).

The input is a bench run; for the radar `futbol-radar` must have been run first (homography
points). For pass arrows, `futbol-passes`. Flow:
  1. If the run's preview (`preview.mp4`) is missing or --rerender is given, it is produced with render.py.
  2. Frames in the requested range (--start, --seconds) are sampled at --fps.
  3. Right panel: the players in the radar table (team colour per frame), the last 1 s of trail and
     the projection of the ball onto the pitch through the homography (if the ball is in the air it lands in the wrong place: APPROXIMATE).
  4. A GIF with Pillow (shared palette, loop). With --mp4 an H.264 file is also written from the same frames.

Licence note: a GIF made from broadcast clips stays LOCAL only (broadcast rights). A GIF to be put in the
README must be made from our own (permitted) footage. The default output location is the run folder
(runs/ is outside git).

Usage:
  python scripts/make_demo.py runs/<run> --start 8 --seconds 10 --fps 10 --width 1100 [--mp4]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futbol.io.sink import read_run_table  # noqa: E402
from futbol.radar import L, W, pitch_lines  # noqa: E402
from futbol.colors import add_palette_arg, is_ring, set_palette, team_rgb  # noqa: E402
from futbol.radar import colour_roles  # noqa: E402

BALL_COLOR = (255, 140, 0)


def group_by_frame(d: dict[str, list] | None) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    if not d:
        return out
    keys = list(d)
    for vals in zip(*d.values()):
        r = dict(zip(keys, vals))
        out.setdefault(int(r["frame"]), []).append(r)
    return out


class RadarPanel:
    """Large radar panel: pitch lines, player dots, a short trail and the ball."""

    def __init__(self, height: int, trail_frames: int) -> None:
        self.m = 16
        self.s = (height - 2 * self.m - 28) / W          # px / metre, fit to the panel height
        self.w = int(L * self.s) + 2 * self.m
        self.h = height
        self.trail: dict[int, deque] = {}
        self.trail_frames = trail_frames
        self.lines = pitch_lines()

    def P(self, x: float, y: float) -> tuple[int, int]:
        return int(x * self.s + self.m), int(y * self.s + self.m + 28)

    def draw(self, cv2, rows: list[dict], team: dict[int, int], ball_xy: tuple[float, float] | None,
             title: str, roles: dict[int, str] | None = None) -> np.ndarray:
        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[:] = (28, 92, 44)
        for ln in self.lines:
            q = np.array([self.P(x, y) for x, y in ln], np.int32)
            cv2.polylines(img, [q], False, (225, 225, 225), 2, cv2.LINE_AA)
        seen = set()
        for r in rows:
            tid = int(r["track_id"])
            px, py = float(r["px"]), float(r["py"])
            if not (-3 <= px <= L + 3 and -3 <= py <= W + 3):
                continue
            seen.add(tid)
            self.trail.setdefault(tid, deque(maxlen=self.trail_frames)).append(self.P(px, py))
        for tid in list(self.trail):
            if tid not in seen:
                del self.trail[tid]
        for tid, tr in self.trail.items():
            c = team_rgb(team.get(tid, -1), (roles or {}).get(tid, ""))
            if len(tr) > 1:
                cv2.polylines(img, [np.array(tr, np.int32)], False, c, 3, cv2.LINE_AA)
            ring = is_ring(team.get(tid, -1), (roles or {}).get(tid, ""))      # neutral "other": outline only
            if not ring:
                cv2.circle(img, tr[-1], 11, c, -1, cv2.LINE_AA)
            cv2.circle(img, tr[-1], 11, (0, 0, 0), 4 if ring else 2, cv2.LINE_AA)
            if ring:
                cv2.circle(img, tr[-1], 11, c, 2, cv2.LINE_AA)
        if ball_xy is not None and -3 <= ball_xy[0] <= L + 3 and -3 <= ball_xy[1] <= W + 3:
            p = self.P(*ball_xy)
            cv2.circle(img, p, 8, BALL_COLOR, -1, cv2.LINE_AA)
            cv2.circle(img, p, 8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, title, (self.m, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return img


def ball_on_pitch(ball_rows: list[dict], hrow: list[dict]) -> tuple[float, float] | None:
    """Convert the ball pixel position (original pixels) to pitch metres with the inverse of the homography."""
    if not ball_rows or not hrow:
        return None
    H = np.array([[hrow[0][f"h{i}{j}"] for j in range(3)] for i in range(3)], np.float64)
    b = ball_rows[0]
    p = np.linalg.solve(H, np.array([b["x"], b["y"], 1.0]))
    if abs(p[2]) < 1e-9:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", type=Path)
    p.add_argument("--start", type=float, default=0.0, help="seconds (relative to the clip start)")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--fps", type=float, default=10.0, help="GIF frame rate")
    p.add_argument("--width", type=int, default=960, help="total width (px)")
    p.add_argument("--colors", type=int, default=96, help="number of GIF palette colours (for size)")
    p.add_argument("--out", type=Path, help="default: <run>/demo.gif")
    p.add_argument("--mp4", action="store_true", help="also write demo.mp4 from the same frames")
    p.add_argument("--rerender", action="store_true", help="regenerate preview.mp4")
    p.add_argument("--video", type=Path, help="if the video path in the run has moved")
    add_palette_arg(p)
    a = p.parse_args(argv)
    set_palette(a.palette)

    import cv2
    from PIL import Image

    run = a.run
    rep = json.loads((run / "report.json").read_text())
    radar = read_run_table(run, "radar")
    if radar is None:
        p.error("the run has no radar table: first run futbol-radar <run> --points configs/homography/<clip>.yaml")
    preview = run / "preview.mp4"
    if a.rerender or not preview.exists():
        from futbol.render import render_run

        render_run(run, video=a.video)
    from futbol.radar import excluded_track_ids

    skip = excluded_track_ids(run)                 # config ignore_tracks / off-pitch officials
    by_radar = group_by_frame({k: [v for v, i in zip(vals, radar['track_id']) if int(i) not in skip] for k, vals in radar.items()})
    by_team = group_by_frame(read_run_table(run, "team_frames"))
    by_ball = group_by_frame(read_run_table(run, "ball"))
    by_h = group_by_frame(read_run_table(run, "homography"))
    roles = colour_roles(run)
    team_track: dict[int, int] = {}
    tt = read_run_table(run, "teams")
    if tt:
        team_track = {int(i): int(t) for i, t in zip(tt["track_id"], tt["team"])}

    fps_src = float(rep["source"]["fps"])
    last_slot = -1
    f0, f1 = int(round(a.start * fps_src)), int(round((a.start + a.seconds) * fps_src))
    frames: list[np.ndarray] = []
    panel = None
    with av.open(str(preview)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i >= f1:
                break
            # For the trail, the radar positions of the frames in between are also fed to the panel (without drawing).
            if i < f0 - int(fps_src):
                continue
            img = fr.to_ndarray(format="rgb24")
            if panel is None:
                panel = RadarPanel(img.shape[0], trail_frames=max(2, int(fps_src)))
            team = {**team_track, **{int(r["track_id"]): int(r["team"]) for r in by_team.get(i, [])}}
            rimg = panel.draw(cv2, by_radar.get(i, []), team, ball_on_pitch(by_ball.get(i, []), by_h.get(i, [])),
                              "radar (homography: hand-set 4+ points, APPROXIMATE)", roles)
            # Sample by time (the duration stays right even for non-integer ratios such as 25 fps -> 10 fps).
            slot = int((i - f0) * a.fps / fps_src) if i >= f0 else -1
            if slot < 0 or slot == last_slot:
                continue
            last_slot = slot
            both = np.hstack([img, rimg])
            h = int(round(both.shape[0] * a.width / both.shape[1]))
            frames.append(cv2.resize(both, (a.width, h), interpolation=cv2.INTER_AREA))
    if not frames:
        p.error("no frames in the selected range (--start/--seconds)")

    out = a.out or run / "demo.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Shared palette: from the middle frame (reduces colour flicker), dithering off (keeps the size small).
    pal = Image.fromarray(frames[len(frames) // 2]).quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT)
    imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(round(1000 / a.fps)), loop=0,
                 optimize=True)
    info = {"gif": str(out), "frames": len(frames), "size_kb": round(out.stat().st_size / 1024),
            "width": frames[0].shape[1], "height": frames[0].shape[0]}
    if a.mp4:
        mp4 = out.with_suffix(".mp4")
        with av.open(str(mp4), "w") as c:
            s = c.add_stream("libx264", rate=int(round(a.fps)))
            s.width, s.height = frames[0].shape[1] // 2 * 2, frames[0].shape[0] // 2 * 2
            s.pix_fmt = "yuv420p"
            s.options = {"crf": "23"}
            for f in frames:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:s.height, :s.width]),
                                                              format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
        info["mp4"] = str(mp4)
        info["mp4_kb"] = round(mp4.stat().st_size / 1024)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
