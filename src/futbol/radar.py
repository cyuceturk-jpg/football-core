"""Homography prototype and bird's-eye radar (first step).

Method:
  1. A homography H_0 from >= 4 hand-entered image <-> pitch points in the first frame (pitch metres ->
     image original pixels), `cv2.findHomography` (least squares with more than 4 points).
  2. Frame-to-frame propagation: with the consecutive-frame transform A_t of the camera stage
     (camera.py; original pixel of the previous frame -> this frame), H_t = A_t @ H_{t-1}.
  3. The player's foot point (bottom centre of the box) is projected to pitch coordinates with H_t^-1 -> radar.
  4. Keyframes (optional, YAML `keyframes:`): points are also entered by hand on intermediate frames.
     Between two keyframes the H propagated forward and backward is blended by time (chain_homographies);
     accumulated drift is corrected this way. At every keyframe the difference between the "forward-propagated H"
     and the "hand-set H" is written in metres to radar_summary.json (drift_at_keyframes): a direct
     measure of the propagation drift.

Off-pitch official filtering:
  The role-class fine-tuned model takes officials in yellow vests in front of the advertising boards for
  "referees". The homography gives their position relative to the pitch: a track whose role is "referee"
  and that is more than `margin_m` outside the pitch rectangle in at least `min_ratio` of its frames is
  written to the `excluded` table (render does not draw it, stats does not count it). The assistant referee
  runs just outside the line (0-2 m); `margin_m` keeps them inside. Only tracks whose role is "referee" are
  excluded; players and goalkeepers are left alone.

Known limits (prototype):
  - A_t is a partial affine (shift, rotation, scale): the camera's pan/tilt also changes the perspective,
    which is not modelled. The error accumulates over time (camera.py measurement: p90 ~6 px over 24 frames;
    it can be metres over 30 s and should be measured). A lasting fix: correct H at intervals by
    matching pitch lines.
  - After a camera reset (cut, dropped frame) H is unknown: no radar is written until the next keyframe
    (propagation backward from a keyframe reaches back to the cut).
  - It runs after the run and reads the tables in one go (clip scale; for match scale it should be read
    window by window).

Usage:
    futbol-radar runs/<run> --points configs/homography/<clip>.yaml   # radar + homography tables
    futbol-render runs/<run> --radar                                   # radar in the corner, lines on the pitch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from futbol.io.sink import read_run_table

L, W = 105.0, 68.0


def pitch_lines(length: float = L, width: float = W, n_arc: int = 48) -> list[np.ndarray]:
    """Pitch lines (metres), each an (N,2) polyline. FIFA dimensions."""
    lines = [np.array([[0, 0], [length, 0], [length, width], [0, width], [0, 0]], float),
             np.array([[length / 2, 0], [length / 2, width]], float)]
    a = np.linspace(0, 2 * np.pi, n_arc)
    lines.append(np.c_[length / 2 + 9.15 * np.cos(a), width / 2 + 9.15 * np.sin(a)])
    for x0, s in ((0.0, 1), (length, -1)):
        for d, h in ((16.5, 40.32), (5.5, 18.32)):     # penalty area, six-yard box
            y0 = (width - h) / 2
            lines.append(np.array([[x0, y0], [x0 + s * d, y0], [x0 + s * d, y0 + h], [x0, y0 + h]], float))
        # Penalty arc: the part of the 9.15 m arc centred on the penalty spot (11 m) that lies outside the penalty area
        ang = np.arccos((16.5 - 11.0) / 9.15)
        t = np.linspace(-ang, ang, 16)
        lines.append(np.c_[x0 + s * (11.0 + 9.15 * np.cos(t)), width / 2 + 9.15 * np.sin(t)])
    return lines


def spots(length: float = L, width: float = W) -> np.ndarray:
    """Penalty spots and centre spot (metres). For a position-specific ball rule."""
    return np.array([[11.0, width / 2], [length / 2, width / 2], [length - 11.0, width / 2]])


def homography_from_points(points: list[dict[str, Any]]) -> np.ndarray:
    """Homography from pitch (metres) to image (original pixels)."""
    import cv2

    src = np.array([p["pitch"] for p in points], np.float64)
    dst = np.array([p["image"] for p in points], np.float64)
    if len(src) < 4:
        raise ValueError("a homography needs at least 4 points")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("homography could not be computed (the points may be collinear)")
    return H / H[2, 2]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N,2) points with H."""
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _affine3(r: dict[str, Any]) -> np.ndarray:
    return np.array([[r["a"], r["b"], r["tx"]], [r["c"], r["d"], r["ty"]], [0.0, 0.0, 1.0]])


def load_keyframes(cfg: dict[str, Any]) -> list[tuple[int, list[dict[str, Any]]]]:
    """Keyframes from the YAML: the top-level `frame` + `points` is the first, the `keyframes:` list gives extra ones.
    Returns a list of (frame, points) sorted by frame number."""
    keys = [(int(cfg.get("frame", 0)), cfg["points"])]
    keys += [(int(k["frame"]), k["points"]) for k in cfg.get("keyframes") or []]
    frames = [f for f, _ in keys]
    if len(set(frames)) != len(frames):
        raise ValueError(f"the same frame is a keyframe twice: {frames}")
    return sorted(keys, key=lambda x: x[0])


def _norm(H: np.ndarray) -> np.ndarray:
    return H / H[2, 2]


def chain_homographies(frames: list[int], A: dict[int, np.ndarray], reset: dict[int, bool],
                       keys: dict[int, np.ndarray]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Propagate H from the keyframes to every frame with the camera motion.

    Forward: H_t = A_t @ H_{t-1} (from the nearest previous keyframe). Backward: H_{t-1} = A_t^-1 @ H_t (from
    the nearest next keyframe). Between two keyframes the two are blended linearly by time:
    w = (t - k_i) / (k_{i+1} - k_i), H = (1-w)·H_forward + w·H_backward (normalised so h22 = 1). So there
    is no jump at a keyframe and the accumulated drift is spread over the frames in between. A cut (reset) breaks the chain.
    Returns (frame -> blended H, keyframe -> the H propagated forward to that frame; for measuring the drift)."""
    fwd: dict[int, tuple[np.ndarray, int]] = {}
    arrived: dict[int, np.ndarray] = {}
    H, src = None, None
    for f in frames:
        if H is not None:
            H = None if reset[f] else _norm(A[f] @ H)
        if f in keys:
            if H is not None:
                arrived[f] = H
            H, src = keys[f], f
        if H is not None:
            fwd[f] = (H, src)
    bwd: dict[int, tuple[np.ndarray, int]] = {}
    H, src = None, None
    for i in range(len(frames) - 1, -1, -1):
        f = frames[i]
        if H is not None:
            nxt = frames[i + 1]
            H = None if reset[nxt] else _norm(np.linalg.inv(A[nxt]) @ H)
        if f in keys:
            H, src = keys[f], f
        if H is not None:
            bwd[f] = (H, src)
    out: dict[int, np.ndarray] = {}
    for f in frames:
        a, b = fwd.get(f), bwd.get(f)
        if a and b and a[1] != b[1]:
            w = (f - a[1]) / (b[1] - a[1])
            out[f] = _norm((1 - w) * a[0] + w * b[0])
        elif a or b:
            out[f] = (a or b)[0]
    return out, arrived


def outside_distance(px: np.ndarray, py: np.ndarray, length: float = L, width: float = W) -> np.ndarray:
    """Distance of a point from the pitch rectangle (metres); 0 inside the pitch."""
    dx = np.maximum(np.maximum(-px, px - length), 0.0)
    dy = np.maximum(np.maximum(-py, py - width), 0.0)
    return np.hypot(dx, dy)


def outside_officials(roles: dict[int, str], radar_rows: list[dict[str, Any]], margin_m: float = 2.0,
                      min_ratio: float = 0.5, role: str = "referee") -> list[dict[str, Any]]:
    """Tracks whose role is `role` and that are more than margin_m outside the pitch in >= min_ratio of their frames."""
    by_track: dict[int, list[dict[str, Any]]] = {}
    for r in radar_rows:
        by_track.setdefault(int(r["track_id"]), []).append(r)
    out = []
    for tid, rs in sorted(by_track.items()):
        if roles.get(tid) != role:
            continue
        d = outside_distance(np.array([r["px"] for r in rs]), np.array([r["py"] for r in rs]))
        ratio = float((d > margin_m).mean())
        if ratio >= min_ratio:
            out.append({"t": float(min(r["t"] for r in rs)), "track_id": tid, "role": role,
                        "frames": len(rs), "outside_ratio": round(ratio, 3),
                        "median_dist_m": round(float(np.median(d)), 2)})
    return out


def excluded_track_ids(run_dir: str | Path) -> set[int]:
    """Tracks excluded by `futbol-radar` plus the config's `ignore_tracks` (empty set if none)."""
    from futbol.overrides import for_run

    t = read_run_table(Path(run_dir), "excluded")
    return ({int(i) for i in t["track_id"]} if t else set()) | set(for_run(run_dir).ignore)


def track_roles(trk: dict[str, Any]) -> dict[int, str]:
    """Majority role per track ("" = no role). Empty if the tracks table has no `role`."""
    if "role" not in trk:
        return {}
    votes: dict[int, dict[str, int]] = {}
    for tid, role in zip(trk["track_id"], trk["role"]):
        if role:
            v = votes.setdefault(int(tid), {})
            v[role] = v.get(role, 0) + 1
    return {tid: max(v, key=v.get) for tid, v in votes.items()}


def drift_m(H_pred: np.ndarray, H_key: np.ndarray, image_pts: np.ndarray, step: float = 40.0) -> dict[str, float]:
    """Difference (metres) between the forward-propagated H and the hand-set H: grid points in the image
    rectangle covered by the keyframe points are projected to the pitch with both H."""
    (x0, y0), (x1, y1) = image_pts.min(0), image_pts.max(0)
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1, step), np.arange(y0, y1 + 1, step))
    g = np.c_[gx.ravel(), gy.ravel()]
    d = np.linalg.norm(project(np.linalg.inv(H_pred), g) - project(np.linalg.inv(H_key), g), axis=1)
    return {"median_m": round(float(np.median(d)), 2), "p90_m": round(float(np.percentile(d, 90)), 2),
            "max_m": round(float(d.max()), 2)}


PENALTY_DEPTH_M, PENALTY_HALF_WIDTH_M = 16.5, 20.16     # penalty area: 16.5 m from the goal line, 40.32 m wide


def other_tracks(run_dir: str | Path) -> list[dict[str, Any]]:
    """Every track whose team is "other" (2): id, detector role, mean pitch position, duration and goalkeeper-area share.

    kind (what the colour logic does with it):
      "referee"     the detector role is "referee"                      -> yellow
      "goalkeeper"  the role is "goalkeeper", or the track spends > 50 % of its radar frames inside a penalty area -> grey
      "unassigned"  anything else (role player / no role): not a referee, not a keeper -> neutral ring, never yellow/grey
    """
    from futbol.io.sink import read_run_table

    teams, rad = read_run_table(run_dir, "teams"), read_run_table(run_dir, "radar")
    roles = track_roles(read_run_table(run_dir, "tracks") or {})
    if not teams:
        return []
    pos: dict[int, list[tuple[float, float, float]]] = {}
    for t, tid, px, py in zip((rad or {}).get("t", []), (rad or {}).get("track_id", []), (rad or {}).get("px", []),
                              (rad or {}).get("py", [])):
        pos.setdefault(int(tid), []).append((float(t), float(px), float(py)))
    out = []
    for tid in sorted({int(i) for i, t in zip(teams["track_id"], teams["team"]) if int(t) == 2}):
        pts = np.array(pos.get(tid, []), float).reshape(-1, 3)
        in_box = (((pts[:, 1] < PENALTY_DEPTH_M) | (pts[:, 1] > L - PENALTY_DEPTH_M))
                  & (np.abs(pts[:, 2] - W / 2) < PENALTY_HALF_WIDTH_M)) if len(pts) else np.zeros(0, bool)
        share = float(in_box.mean()) if len(pts) else 0.0
        role = roles.get(tid, "")
        kind = "referee" if role == "referee" else "goalkeeper" if (role == "goalkeeper" or share > 0.5) else "unassigned"
        out.append({"track_id": tid, "role": role or "-", "mean_px": float(pts[:, 1].mean()) if len(pts) else None,
                    "mean_py": float(pts[:, 2].mean()) if len(pts) else None,
                    "duration_s": float(pts[:, 0].max() - pts[:, 0].min()) if len(pts) else 0.0,
                    "goal_area_share": share, "kind": kind})
    return out


def colour_roles(run_dir: str | Path) -> dict[int, str]:
    """Role per "other" track for marker colours (see other_tracks): "referee" / "goalkeeper" / "unassigned".
    Only these tracks need a role: team 0 / 1 markers use the palette team colour."""
    from futbol.overrides import for_run

    roles = {r["track_id"]: r["kind"] for r in other_tracks(run_dir)}
    ov = for_run(run_dir)                                   # manual lists win, whatever the team
    roles.update({i: "goalkeeper" for i in ov.goalkeeper})
    roles.update({i: "referee" for i in ov.referee})
    return roles


def build_radar(run_dir: str | Path, points_file: str | Path, margin_m: float = 2.0,
                min_ratio: float = 0.5, exclude_officials: bool = True) -> dict[str, Any]:
    """Write the homography and radar tables from the run's camera and tracks tables."""
    import yaml

    run_dir = Path(run_dir)
    cfg = yaml.safe_load(Path(points_file).read_text())
    keyframes = load_keyframes(cfg)
    keys, reproj, key_pts = {}, {}, {}
    for f, pts_ in keyframes:
        Hk = homography_from_points(pts_)
        img = np.array([p["image"] for p in pts_], float)
        keys[f], key_pts[f] = Hk, img
        reproj[f] = np.linalg.norm(project(Hk, np.array([p["pitch"] for p in pts_], float)) - img, axis=1)

    cam = read_run_table(run_dir, "camera")
    trk = read_run_table(run_dir, "tracks")
    by_frame: dict[int, list[int]] = {}
    for i, f in enumerate(trk["frame"]):
        by_frame.setdefault(f, []).append(i)

    order = np.argsort(cam["frame"])
    frames = [int(cam["frame"][k]) for k in order]
    t_of = {int(cam["frame"][k]): cam["t"][k] for k in order}
    A = {int(cam["frame"][k]): _affine3({c: cam[c][k] for c in ("a", "b", "tx", "c", "d", "ty")}) for k in order}
    reset = {int(cam["frame"][k]): bool(cam["reset"][k]) for k in order}
    Hs, arrived = chain_homographies(frames, A, reset, keys)

    homo_rows, radar_rows = [], []
    lost_at, seen = None, False
    for f in frames:
        t = t_of[f]
        H = Hs.get(f)
        if H is None:
            if seen and lost_at is None:
                lost_at = t       # after a cut (until the next keyframe) H is unknown
            continue
        seen = True
        homo_rows.append({"t": t, "frame": f, **{f"h{i}{j}": float(H[i, j]) for i in range(3) for j in range(3)}})
        idx = by_frame.get(f, [])
        if idx:
            feet = np.array([[trk["foot_x"][i], trk["foot_y"][i]] for i in idx])
            xy = project(np.linalg.inv(H), feet)
            for i, (px, py) in zip(idx, xy):
                radar_rows.append({"t": t, "frame": f, "track_id": trk["track_id"][i],
                                   "px": float(px), "py": float(py)})
    excluded = (outside_officials(track_roles(trk), radar_rows, margin_m, min_ratio)
                if exclude_officials else [])
    for name, rows in (("homography", homo_rows), ("radar", radar_rows), ("excluded", excluded)):
        d = run_dir / name
        if not rows:
            for old in d.glob("part-*.parquet"):      # a table left from an old run must not corrupt the new result
                old.unlink()
            continue
        d.mkdir(exist_ok=True)
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), d / "part-00000.parquet")
    xy = np.array([[r["px"], r["py"]] for r in radar_rows]) if radar_rows else np.zeros((0, 2))
    inside = ((xy[:, 0] >= -2) & (xy[:, 0] <= L + 2) & (xy[:, 1] >= -2) & (xy[:, 1] <= W + 2)).mean() if len(xy) else 0.0
    summary = {"points_file": str(points_file), "points": len(cfg["points"]),
               "keyframes": [f for f, _ in keyframes],
               "reprojection_px": [round(float(v), 1) for v in reproj[keyframes[0][0]]],
               "keyframe_reprojection_px_max": {str(f): round(float(r.max()), 1) for f, r in reproj.items()},
               "drift_at_keyframes": {str(f): drift_m(H, keys[f], key_pts[f]) for f, H in arrived.items()},
               "frames_with_h": len(homo_rows), "lost_at_s": lost_at,
               "radar_rows": len(radar_rows), "inside_pitch_ratio": round(float(inside), 4),
               "excluded_officials": {"margin_m": margin_m, "min_ratio": min_ratio,
                                      "tracks": [e["track_id"] for e in excluded]}}
    (run_dir / "radar_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


class RadarView:
    """Bird's-eye radar on the preview frame (bottom-right corner) and the lines projected onto the pitch."""

    def __init__(self, scale_px_per_m: float = 3.0, margin: int = 6) -> None:
        self.s = scale_px_per_m
        self.m = margin
        self.lines = pitch_lines()

    def draw_lines_on_frame(self, cv2, img, H: np.ndarray, sx: float, sy: float) -> None:
        """Draw the pitch lines projected through the homography on the frame (to check accuracy by eye)."""
        S = np.diag([1 / sx, 1 / sy, 1.0])
        Hw = S @ H
        for ln in self.lines:
            # Split long lines with intermediate points (they stay straight under perspective but this is safe for clipping)
            dense = np.vstack([np.linspace(a, b, 20) for a, b in zip(ln[:-1], ln[1:])])
            p = np.c_[dense, np.ones(len(dense))] @ Hw.T
            ok = p[:, 2] > 1e-6
            q = (p[ok, :2] / p[ok, 2:3]).astype(np.int32)
            if len(q) > 1:
                cv2.polylines(img, [q], False, (0, 230, 230), 1, cv2.LINE_AA)

    def draw_inset(self, cv2, img, rows: list[dict[str, Any]], team_of: dict[int, int],
                   roles: dict[int, str] | None = None) -> None:
        from futbol.colors import get_palette, hex_to_rgb, is_ring, team_rgb

        pal = get_palette()

        s, m = self.s, self.m
        w, h = int(L * s) + 2 * m, int(W * s) + 2 * m
        H, Wimg = img.shape[:2]
        x0, y0 = Wimg - w - 10, H - h - 10
        roi = img[y0:y0 + h, x0:x0 + w]
        roi[:] = (roi * 0.25 + np.array(hex_to_rgb(pal.pitch_bg) if pal.name == "kit" else (20, 90, 40)) * 0.75).astype(np.uint8)
        for ln in self.lines:
            q = (ln * s + m).astype(np.int32)
            cv2.polylines(roi, [q], False, hex_to_rgb(pal.pitch_line) if pal.name == "kit" else (230, 230, 230), 1, cv2.LINE_AA)
        for r in rows:
            px, py = r["px"], r["py"]
            if not (-3 <= px <= L + 3 and -3 <= py <= W + 3):
                continue
            tid = int(r["track_id"])
            tm, role = team_of.get(tid, -1), (roles or {}).get(tid, "")
            c = team_rgb(tm, role)
            p = (int(px * s + m), int(py * s + m))
            if is_ring(tm, role):                 # neutral "other" track: outline only
                cv2.circle(roi, p, 3, c, 1, cv2.LINE_AA)
            else:
                cv2.circle(roi, p, 3, c, -1, cv2.LINE_AA)
                cv2.circle(roi, p, 3, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "radar (homography PROTOTYPE, estimated 4+ points)", (x0, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Homography prototype: build the radar table (no model)")
    p.add_argument("run", type=Path)
    p.add_argument("--points", type=Path, required=True, help="configs/homography/<clip>.yaml")
    p.add_argument("--margin-m", type=float, default=2.0,
                   help="a track whose role is referee is excluded if it is this far outside the pitch (default 2 m)")
    p.add_argument("--no-exclude-officials", action="store_true", help="turn off off-pitch official exclusion")
    a = p.parse_args(argv)
    print(json.dumps(build_radar(a.run, a.points, margin_m=a.margin_m,
                                 exclude_officials=not a.no_exclude_officials), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
