"""EXPERIMENTAL pass detection: possession of the ball passing from one player to another.

Input (run tables): `ball` (the ball selected in the frame, owner = nearby player, ball.py), `team_frames`
(team per frame, team.py), `tracks`, optionally `radar` (pitch metres, radar.py), `frame_quality`.

Method:
  0. Touches (touches.py): head/chest proximity and the moments the ball changes direction are added to
     possession; short spells where the ball passes over without changing direction are dropped.
     Short A -> B -> A back-and-forths that do not change direction or are impossibly fast are dropped.
  1. Possession spells: consecutive frames with the same ball owner (owner >= 0); an ownerless stretch
     shorter than `join_gap_s` does not split them. Only a spell lasting at least `min_spell_s` (0.08 s =
     2 frames at 25 fps) counts: a single frame of "owner" (a ball rolling past) does not. Measured: 0.2 s
     missed the real 1-3 frame touches in the goalkeeper clip (2->4, 4->24, 24->8); in the 0-pass clip
     it added 3 false passes at 25 s.
  2. Event: if the owners of two consecutive spells differ and the time between them is <= `max_pass_s`:
       - same team (A->A, B->B)      -> "completed_pass"
       - different team (A->B)       -> "turnover" (a pass, an intercepted ball or a lost duel)
       - team "other"/unknown        -> "unclear"
     If a frame was dropped in between (frame filter), no event is written.
  3. Distance: between the foot point of the passer in the last possession frame and the foot point of the
     receiver in the first frame, in pitch metres (if there is a radar; APPROXIMATE). >= `long_m` (30 m) is
     "long", otherwise "short".

Known limits (which is why it is EXPERIMENTAL):
  - The touch is estimated from the image (2D): depth is unknown. If ball detection fails (a long ball in the
    air) possession is bridged by "filling" or never seen; long passes can be missed.
  - An identity switch (ID switch) in tracking produces a false "pass" (the same player with two IDs).
  - One-twos and short touches can be missed because of min_spell_s.

Usage:
    futbol-passes runs/<run>          # passes.csv + passes table (for the preview arrows)
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from futbol.io.sink import read_run_table
from futbol.colors import add_palette_arg, set_palette
from futbol.names import player_names
from futbol.overrides import apply_team_frames, for_run
from futbol.touches import find_kinks, is_flyby, touch_owners

TEAM_NAME = {0: "A", 1: "B", 2: "other", -1: "?"}


def spells(frames: list[int], owners: list[int], fps: float, join_gap_s: float = 0.4,
           min_spell_s: float = 0.08) -> list[dict[str, int]]:
    """Possession spells: [{owner, start, end}] (frame numbers). The input is in frame order."""
    out: list[dict[str, int]] = []
    gap = int(round(join_gap_s * fps))
    for f, o in zip(frames, owners):
        if o < 0:
            continue
        if out and out[-1]["owner"] == o and f - out[-1]["end"] <= gap + 1:
            out[-1]["end"] = f
        else:
            out.append({"owner": o, "start": f, "end": f})
    min_len = max(1, int(round(min_spell_s * fps)))
    return [s for s in out if s["end"] - s["start"] + 1 >= min_len]


def drop_bounces(sp: list[dict[str, int]], pitch: dict, t_of: dict[int, float], kinked: set,
                 fps: float, short_s: float = 0.6, max_speed_ms: float = 36.0,
                 slack_m: float = 3.0) -> list[dict[str, int]]:
    """Remove a false back-and-forth of the form A -> B -> A: if the middle B spell is short (< `short_s`)
    and (a) there is no moment in B where the ball changes direction, or (b) the round-trip distance is
    larger than the ball can travel (`max_speed_ms`, ~130 km/h; `slack_m` allows for pitch-position error),
    B is dropped. Two players side by side or a wrong ball detection far away give this pattern. In a real
    single touch (a header back, a one-two) the ball changes direction and the distance fits the time.
    """
    sp = list(sp)
    i = 1
    while i + 1 < len(sp):
        a, b, c = sp[i - 1], sp[i], sp[i + 1]
        if a["owner"] == c["owner"] != b["owner"] and (b["end"] - b["start"] + 1) / fps < short_s:
            turned = any((f, b["owner"]) in kinked for f in range(b["start"], b["end"] + 1))
            pa_, pb_ = pitch.get((a["end"], a["owner"])), pitch.get((b["start"], b["owner"]))
            too_fast = False
            if pa_ and pb_:
                there_and_back = 2 * float(np.hypot(pb_[0] - pa_[0], pb_[1] - pa_[1]))
                too_fast = there_and_back - slack_m > max_speed_ms * (t_of[c["start"]] - t_of[a["end"]])
            if too_fast or not turned:
                del sp[i]
                i = max(1, i - 1)
                continue
        i += 1
    return sp


def classify(team_from: int, team_to: int) -> str:
    if team_from in (0, 1) and team_to in (0, 1):
        return "completed_pass" if team_from == team_to else "turnover"
    return "unclear"


def detect_passes(run_dir: str | Path, max_pass_s: float = 4.0, long_m: float = 30.0,
                  join_gap_s: float = 0.4, min_spell_s: float = 0.08,
                  use_touches: bool = True) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    rep = json.loads((run_dir / "report.json").read_text())
    fps = rep["source"]["fps"]
    ball = read_run_table(run_dir, "ball")
    if ball is None:
        return []
    o = np.argsort(ball["frame"])
    frames = [int(ball["frame"][i]) for i in o]
    ov = for_run(run_dir)
    ignored = ov.ignore | ov.referee                            # broken tracks and referees never own the ball
    owners = [-1 if int(ball["owner"][i]) in ignored else int(ball["owner"][i]) for i in o]
    t_of = {int(f): float(t) for f, t in zip(ball["frame"], ball["t"])}

    tf = apply_team_frames(run_dir, read_run_table(run_dir, "team_frames")) or {"frame": [], "track_id": [], "team": []}
    team_at = {(f, i): tm for f, i, tm in zip(tf["frame"], tf["track_id"], tf["team"])}
    team_votes: dict[int, list[int]] = {}
    for i, tm in zip(tf["track_id"], tf["team"]):
        team_votes.setdefault(int(i), []).append(int(tm))
    trk = read_run_table(run_dir, "tracks")
    foot = {(f, i): (x, y) for f, i, x, y in zip(trk["frame"], trk["track_id"], trk["foot_x"], trk["foot_y"])}
    rad = read_run_table(run_dir, "radar")
    pitch = {(f, i): (x, y) for f, i, x, y in zip(rad["frame"], rad["track_id"], rad["px"], rad["py"])} if rad else {}
    fq = read_run_table(run_dir, "frame_quality")
    bad = sorted(f for f, ok in zip(fq["frame"], fq["ok"]) if not ok) if fq else []

    def team(i: int, f: int) -> int:
        """The team in that frame; otherwise the track's majority team."""
        tm = team_at.get((f, i))
        if tm is not None:
            return int(tm)
        v = team_votes.get(i)
        return int(np.bincount(v).argmax()) if v else -1

    det, cams, boxes = {}, {}, {}
    if use_touches and "x" in ball and "y1" in trk:
        susp = ball.get("suspicious", [False] * len(ball["frame"]))
        src = ball.get("source", ["detected"] * len(ball["frame"]))
        det = {int(f): (x, y) for f, x, y, k, q in zip(ball["frame"], ball["x"], ball["y"], src, susp)
               if k == "detected" and not q}
        cam = read_run_table(run_dir, "camera")
        if cam:
            cams = {int(f): m for f, *m in zip(cam["frame"], cam["a"], cam["b"], cam["tx"], cam["c"],
                                               cam["d"], cam["ty"])}
        for f, i, x1, y1, x2, y2 in zip(trk["frame"], trk["track_id"], trk["x1"], trk["y1"], trk["x2"],
                                        trk["y2"]):
            boxes.setdefault(int(f), {})[int(i)] = (x1, y1, x2, y2)
    scale = rep["source"].get("height", 1080) / 1080.0
    kinks = []
    if det:
        kinks = find_kinks(det, cams, boxes, fps, scale=scale)
        owners = touch_owners(frames, owners, det, boxes, kinks)
    # The short-spell threshold is applied after touches: a one-frame touch that changes direction (header, volley) counts.
    min_len = max(1, int(round(min_spell_s * fps)))
    kinked = {(k["frame"], k["owner"]) for k in kinks}
    sp = [s for s in spells(frames, owners, fps, join_gap_s, 0.0)
          if s["end"] - s["start"] + 1 >= min_len
          or any((f, s["owner"]) in kinked for f in range(s["start"], s["end"] + 1))]
    if det:
        sp = [s for s in sp if not is_flyby(s, det, cams, kinks, fps, scale=scale)]
    sp = drop_bounces(sp, pitch, t_of, kinked, fps)
    names = player_names(run_dir)
    events = []
    for a, b in zip(sp, sp[1:]):
        if a["owner"] == b["owner"]:
            continue
        ta, tb = t_of[a["end"]], t_of[b["start"]]
        # If a frame was dropped (not live play) in between, the possession chain is broken: do not count a pass.
        if tb - ta > max_pass_s or bisect.bisect_right(bad, a["end"]) < bisect.bisect_left(bad, b["start"]):
            continue
        tm_a, tm_b = team(a["owner"], a["end"]), team(b["owner"], b["start"])
        pa_, pb_ = pitch.get((a["end"], a["owner"])), pitch.get((b["start"], b["owner"]))
        dist = float(np.hypot(pb_[0] - pa_[0], pb_[1] - pa_[1])) if pa_ and pb_ else None
        fa, fb = foot.get((a["end"], a["owner"])), foot.get((b["start"], b["owner"]))
        events.append({
            "t_start": round(ta, 2), "t_end": round(tb, 2), "frame_start": a["end"], "frame_end": b["start"],
            "from_track": a["owner"], "to_track": b["owner"],
            "from_player": names.get(a["owner"], f"track {a['owner']}"),
            "to_player": names.get(b["owner"], f"track {b['owner']}"),
            "from_team": TEAM_NAME[tm_a], "to_team": TEAM_NAME[tm_b], "result": classify(tm_a, tm_b),
            "distance_m_approx": round(dist, 1) if dist is not None else None,
            "length": ("long" if dist >= long_m else "short") if dist is not None else None,
            "from_x": fa[0] if fa else None, "from_y": fa[1] if fa else None,
            "to_x": fb[0] if fb else None, "to_y": fb[1] if fb else None,
        })
    return events


def write_passes(run_dir: str | Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    run_dir = Path(run_dir)
    cols = ["t_start", "t_end", "frame_start", "frame_end", "from_track", "to_track", "from_player",
            "to_player", "from_team", "to_team",
            "result", "distance_m_approx", "length"]
    with open(run_dir / "passes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(events)
    d = run_dir / "passes"
    d.mkdir(exist_ok=True)
    part = d / "part-00000.parquet"
    if not events and part.exists():
        part.unlink()  # arrows left from a previous run must not show in the preview (our own output)
    if events:
        # For the preview: a 't' column (same format as the pipeline tables), 'frame' = event end
        pq.write_table(pa.Table.from_pylist([{**e, "t": e["t_end"], "frame": e["frame_end"]} for e in events]),
                       part)
    counts: dict[str, int] = {}
    for e in events:
        counts[e["result"]] = counts.get(e["result"], 0) + 1
    lengths = {k: sum(1 for e in events if e["length"] == k) for k in ("short", "long")}
    return {"events": len(events), "by_result": counts, "by_length": lengths}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="EXPERIMENTAL pass detection (possession change)")
    p.add_argument("run", type=Path)
    p.add_argument("--max-pass-s", type=float, default=4.0)
    p.add_argument("--min-spell-s", type=float, default=0.08)
    add_palette_arg(p)
    a = p.parse_args(argv)
    set_palette(a.palette)
    ev = detect_passes(a.run, a.max_pass_s, min_spell_s=a.min_spell_s)
    print(json.dumps(write_passes(a.run, ev), ensure_ascii=False))
    for e in ev:
        print(f"  {e['t_start']:6.2f}-{e['t_end']:6.2f} s  {e['from_player']} -> {e['to_player']}  "
              f"(track {e['from_track']} -> {e['to_track']})  {e['result']:13s} {e['distance_m_approx']} m {e['length']}")


if __name__ == "__main__":
    main()
