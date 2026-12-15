"""Ball: candidate tracking, static (suspicious) candidates, one ball per frame, owner and possession filling.

This is a window stage (WindowStage): both "did the candidate move later" and
"where did the ball reappear after a gap" need to see the future.

1) Candidate tracking and the static-candidate rule
   The COCO model can mistake the penalty spot for a ball. Every ball detection is linked from
   frame to frame to a "candidate", with the camera motion compensated (camera.py).
   - A candidate is "moving" if it has moved from its first position (relative to the pitch) by
     `static_px + drift_px_per_frame x elapsed frames`. The threshold grows with time to cover the
     accumulated error of the frame-by-frame camera estimate. If a candidate is not seen for longer
     than `stale_s`, the reference is renewed. This flag is permanent: a ball that arrived by moving
     and is now still (free kick, foul, corner, throw-in) is never suspicious.
   - A candidate seen at least `min_obs` times that never moved while seen is NOT deleted but
     marked `suspicious=True`. Nothing can be decided about a candidate seen less often (it could be
     a one-frame detection of a ball in the air); it is not treated as suspicious. The decision is
     retroactive: if the candidate moves later, its first frames are not suspicious either.
   - If a moving candidate exists in the same frame, it is chosen.
   - Suspicious detections have no owner and are not anchors in possession filling.
   Matching: a candidate seen in at least 3 frames that has never moved matches only within a narrow
   radius (static_px x 1.5); so a real ball passing over it cannot make the penalty spot "moving".
   New and moving candidates use a wide radius (gate_px).

2) Possession gap filling
   If the ball disappears next to a player and reappears next to the same player within `max_gap_s`,
   the frames in between are filled with `source="possession"`. Position: the player's foot point
   (linear interpolation if there is no track in that frame).
   "Next to": ball-foot distance <= near_ratio x player box height.

3) Hysteresis
   With the fine-tuned model the ball at the moment of a kick / under the foot is found with low
   confidence (0.08-0.25) and disappears at the 0.25 threshold. The detector threshold is lowered to
   `weak_threshold`; rows below the threshold are written with `weak=True` and used only here: they
   are invisible to normal selection and candidate tracking. In an empty frame (or one with only a
   suspicious candidate) a weak candidate is accepted if it is near a trusted ball IN A CHAIN, and
   `source="hysteresis"` is written: forward from the previous trusted ball, backward from the next
   trusted ball, for at most `hyst_max_run` frames and `hyst_s` seconds. The radius grows with the
   frame gap (`hyst_px` + `hyst_speed_px` x gap). Possession filling does not overwrite hysteresis frames.

4) A static candidate near a player (`unflag_near`): a ball resting on the ground before a kick used
   to be treated as a static candidate and hidden. If the foot-ball distance <= unflag_near x player
   height the candidate is not suspicious.

Window boundary: a window does not see records before its own start. The candidate state and the
last ball detection (`ball_anchor`) are carried to the next window through `ctx.state` at the end of the
ownership range. max_gap_s must be smaller than the window overlap.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from futbol.camera import IDENTITY, apply


class BallPossessionStage:
    name = "ball"

    def __init__(self, max_gap_s: float = 2.5, near_ratio: float = 1.0,
                 window_overlap_s: float | None = None, static_px: float = 12.0,
                 drift_px_per_frame: float = 0.3, stale_s: float = 1.0, min_obs: int = 3,
                 gate_px: float = 60.0, keep_static_s: float = 3.0, keep_moving_s: float = 0.5,
                 frame_height: int = 1080, fps: float = 25.0, flag_static: bool = True,
                 hysteresis: bool = False, hyst_s: float = 0.5, hyst_px: float = 30.0,
                 hyst_speed_px: float = 25.0, hyst_max_run: int = 10,
                 hyst_backward: bool = True, unflag_near: float | None = None) -> None:
        if window_overlap_s is not None and max_gap_s >= window_overlap_s:
            raise ValueError("ball.max_gap_s must be smaller than the window overlap (length - step)")
        self.max_gap_s = max_gap_s
        self.near_ratio = near_ratio
        self.flag_static = flag_static  # False: rule off, every candidate counts as moving
        self.hysteresis = hysteresis
        self.unflag_near = unflag_near  # None: rule off
        self.hyst_s, self.hyst_max_run, self.hyst_backward = hyst_s, hyst_max_run, hyst_backward
        k = frame_height / 1080.0       # pixel thresholds are given for 1080p
        self.hyst_px, self.hyst_speed = hyst_px * k, hyst_speed_px * k
        self.static_px = static_px * k
        self.gate_px = gate_px * k
        self.keep_static = max(1, int(round(keep_static_s * fps)))
        self.drift = drift_px_per_frame * k
        self.stale = max(1, int(round(stale_s * fps)))
        self.min_obs = min_obs
        self.keep_moving = max(1, int(round(keep_moving_s * fps)))
        self.params = {"max_gap_s": max_gap_s, "near_ratio": near_ratio, "static_px": static_px,
                       "drift_px_per_frame": drift_px_per_frame, "stale_s": stale_s, "min_obs": min_obs,
                       "gate_px": gate_px, "keep_static_s": keep_static_s,
                       "keep_moving_s": keep_moving_s, "flag_static": flag_static,
                       "hysteresis": hysteresis, "hyst_s": hyst_s, "hyst_px": hyst_px,
                       "hyst_speed_px": hyst_speed_px, "hyst_max_run": hyst_max_run,
                       "hyst_backward": hyst_backward, "unflag_near": unflag_near}
        self.filled = self.detected = self.gaps_filled = 0
        self.suspicious = 0             # the selected ball is suspicious (only a static candidate existed)
        self.preferred_moving = 0       # a static candidate existed too, but the moving one was chosen
        self.hysteresis_frames = 0      # frames filled with a weak candidate
        self._next_cand = 0

    # -- helpers -------------------------------------------------------------
    def _owner(self, x: float, y: float, players: list[dict]) -> int:
        best, best_d = -1, math.inf
        for p in players:
            d = math.hypot(p["foot_x"] - x, p["foot_y"] - y)
            if d < best_d and d <= self.near_ratio * (p["y2"] - p["y1"]):
                best, best_d = p["track_id"], d
        return best

    def _near_player(self, r: dict, players: list[dict]) -> bool:
        """A static candidate at a player's foot (foot-ball distance <= unflag_near x box height) is not suspicious:
        a ball resting on the ground before a kick (goal kick, throw-in, free kick) is distinguished from the penalty spot."""
        if self.unflag_near is None:
            return False
        x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
        return any(math.hypot(p["foot_x"] - x, p["foot_y"] - y) <= self.unflag_near * (p["y2"] - p["y1"])
                   for p in players)

    def _track_candidates(self, frames, balls, cams, bad, start_state, commit_end):
        """Give every ball detection a candidate ID. Returns (detection->candidate, candidate->moved?, state to carry)."""
        active = copy.deepcopy(start_state or [])
        assign: dict[tuple[int, int], int] = {}
        moved: dict[int, bool] = {c["id"]: c["moved"] for c in active}
        seen: dict[int, int] = {c["id"]: c["n"] for c in active}
        carry = None
        for f, t in frames:
            if t >= commit_end and carry is None:
                carry = copy.deepcopy(active)
            if f in bad:
                active = []             # dropped frame: candidates are reset, its detections are not used
                continue
            if cams.get(f, {}).get("reset"):
                active = []             # camera cut / first frame: the old candidates are invalid
            m = cams.get(f, {}).get("m", IDENTITY)
            for c in active:
                c["x"], c["y"] = apply(m, c["x"], c["y"])
                c["ox"], c["oy"] = apply(m, c["ox"], c["oy"])
            dets = balls.get(f, [])
            pairs = []
            for j, r in enumerate(dets):
                x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
                for i, c in enumerate(active):
                    d = math.hypot(c["x"] - x, c["y"] - y)
                    # A settled static candidate (seen in >= 3 frames, never moved) matches within a narrow
                    # radius: a real ball passing over it cannot make it "moving". New and
                    # moving candidates use a wide radius (a fast ball jumps 20+ px between frames).
                    settled = not c["moved"] and c["n"] >= 3
                    tight = 1.5 * self.static_px + self.drift * (f - c["last"])
                    if d <= (tight if settled else self.gate_px):
                        pairs.append((d, i, j, x, y))
            used_c, used_d = set(), set()
            for d, i, j, x, y in sorted(pairs):
                if i in used_c or j in used_d:
                    continue
                used_c.add(i), used_d.add(j)
                c = active[i]
                c["x"], c["y"], c["last"] = x, y, f
                c["n"] += 1
                if f - c["last_seen"] > self.stale:
                    # The candidate has not been seen for a long time: the accumulated error of the camera
                    # compensation cannot be told apart from real motion. Make no decision, renew the reference.
                    c["ox"], c["oy"], c["of"] = x, y, f
                elif math.hypot(x - c["ox"], y - c["oy"]) > self.static_px + self.drift * (f - c["of"]):
                    # The threshold grows with time: the camera compensation can drift ~drift px per frame.
                    # A slowly dribbled real ball (>= ~1 px/frame) passes the threshold within a few dozen frames.
                    c["moved"] = True
                c["last_seen"] = f
                moved[c["id"]] = moved.get(c["id"], False) or c["moved"]
                seen[c["id"]] = seen.get(c["id"], 0) + 1
                assign[(f, j)] = c["id"]
            for j, r in enumerate(dets):
                if j in used_d:
                    continue
                x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
                c = {"id": self._next_cand, "x": x, "y": y, "ox": x, "oy": y, "of": f, "last": f,
                     "last_seen": f, "moved": False, "n": 1}
                self._next_cand += 1
                active.append(c)
                moved[c["id"]] = False
                seen[c["id"]] = 1
                assign[(f, j)] = c["id"]
            active = [c for c in active
                      if f - c["last"] <= (self.keep_moving if c["moved"] else self.keep_static)]
        # No movement decision can be made about a rarely seen candidate (< min_obs): it is not suspicious.
        static = {cid: (not mv) and seen.get(cid, 0) >= self.min_obs for cid, mv in moved.items()}
        return assign, {cid: not st for cid, st in static.items()}, carry if carry is not None else active

    def _hysteresis(self, frames, rows, weak, bad, players, anchor, tw) -> None:
        """Accept weak candidates by chaining forward and backward (rows is updated in place)."""
        def trusted(r):
            return r is not None and not r["suspicious"] and r["source"] in ("detected", "hysteresis")

        def pick(f, ref):
            cands = weak.get(f)
            if not cands:
                return None
            reach = self.hyst_px + self.hyst_speed * min(abs(f - ref["frame"]), 12)
            best, best_d = None, math.inf
            for r in cands:
                d = math.hypot((r["x1"] + r["x2"]) / 2 - ref["x"], (r["y1"] + r["y2"]) / 2 - ref["y"])
                if d <= reach and d < best_d:
                    best, best_d = r, d
            return best

        def make(f, t, r):
            x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
            owner = self._owner(x, y, players.get(f, []))
            return {"t": t, "frame": f, "x": x, "y": y, "conf": r["conf"], "source": "hysteresis",
                    "suspicious": False, "owner": owner, "owner_raw": owner, "candidate": -1}

        for order in (frames, frames[::-1]) if self.hyst_backward else (frames,):
            ref = anchor if (order is frames and anchor and not anchor["suspicious"]) else None
            run = 0
            for f, t in order:
                if f in bad:
                    ref, run = None, 0
                    continue
                cur = rows.get(f)
                if trusted(cur) and cur["source"] == "detected":
                    ref, run = cur, 0
                    continue
                if ref is None or abs(t - ref["t"]) > self.hyst_s or run >= self.hyst_max_run:
                    if cur is not None and trusted(cur):
                        ref = cur
                    continue
                if trusted(cur):                      # filled in the previous pass
                    ref, run = cur, run + 1
                    continue
                r = pick(f, ref)
                if r is not None:
                    rows[f] = make(f, t, r)
                    ref, run = rows[f], run + 1

    def process(self, tw, ctx) -> dict[str, list[dict[str, Any]]]:
        tables = tw.tables
        frames = sorted({(r["frame"], r["t"]) for r in tables.get("frames", [])})
        bad = {r["frame"] for r in tables.get("frame_quality", []) if not r["ok"]}
        cams = {r["frame"]: {"m": (r["a"], r["b"], r["tx"], r["c"], r["d"], r["ty"]),
                             "reset": r["reset"]} for r in tables.get("camera", [])}
        balls: dict[int, list[dict]] = {}
        weak: dict[int, list[dict]] = {}
        for r in tables.get("detections", []):
            if r["cls"] == "ball" and r["frame"] not in bad:
                (weak if r.get("weak") else balls).setdefault(r["frame"], []).append(r)
        players: dict[int, list[dict]] = {}
        for r in tables.get("tracks", []):
            players.setdefault(r["frame"], []).append(r)

        assign, moved, carry = self._track_candidates(
            frames, balls, cams, bad, ctx.state.get("ball_candidates"), tw.window.commit_end)
        ctx.state["ball_candidates"] = carry

        # 1) One ball per frame: moving candidates first; the one nearest the previous ball, else the most confident.
        rows: dict[int, dict] = {}
        anchor = ctx.state.get("ball_anchor")
        if anchor and anchor["t"] >= tw.window.start:
            anchor = None
        if anchor:
            # The previous window may have thought the candidate "did not move"; if it moved in this
            # window the anchor is now trustworthy. (Rows written by the previous window do not change.)
            susp = self.flag_static and not moved.get(anchor["candidate"], False)
            anchor = {**anchor, "suspicious": susp, "owner": -1 if susp else anchor["owner_raw"]}
        last = anchor if anchor and not anchor["suspicious"] else None
        stats = {"preferred_moving": 0}
        for f, t in frames:
            if f in bad:
                last = None
                continue
            cands = balls.get(f)
            if not cands:
                continue
            tagged = [(r, (not self.flag_static) or moved.get(assign.get((f, j)), False)
                       or self._near_player(r, players.get(f, [])))
                      for j, r in enumerate(cands)]
            mov = [r for r, mv in tagged if mv]
            pool = mov or [r for r, _ in tagged]
            susp = not mov
            if last and not last.get("suspicious") and t - last["t"] <= 0.5:
                c = min(pool, key=lambda r: math.hypot((r["x1"] + r["x2"]) / 2 - last["x"],
                                                       (r["y1"] + r["y2"]) / 2 - last["y"]))
            else:
                c = max(pool, key=lambda r: r["conf"])
            x, y = (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2
            owner = self._owner(x, y, players.get(f, []))
            row = {"t": t, "frame": f, "x": x, "y": y, "conf": c["conf"], "source": "detected",
                   "suspicious": susp, "owner": -1 if susp else owner, "owner_raw": owner,
                   "candidate": assign.get((f, cands.index(c)), -1)}
            rows[f] = row
            if tw.window.owns(t):
                stats["preferred_moving"] += bool(mov) and len(mov) < len(tagged)
            if not susp:
                last = row

        # 1b) Hysteresis: weak candidates in empty / suspicious-only frames (if near a trusted ball in a chain).
        if self.hysteresis and weak:
            self._hysteresis(frames, rows, weak, bad, players, anchor, tw)

        # 2) Fill possession gaps (suspicious detections are not anchors).
        anchors = ([anchor] if anchor and not anchor["suspicious"] else []) + [
            rows[f] for f in sorted(rows) if rows[f]["source"] == "detected" and not rows[f]["suspicious"]]
        for a, b in zip(anchors, anchors[1:]):
            if b["frame"] - a["frame"] <= 1 or a["owner"] < 0 or a["owner"] != b["owner"]:
                continue
            if b["t"] - a["t"] > self.max_gap_s:
                continue
            if any(a["frame"] < f < b["frame"] for f in bad):
                continue
            n = b["frame"] - a["frame"]
            fills = 0
            for f, t in frames:
                if not a["frame"] < f < b["frame"] or rows.get(f, {}).get("source") == "hysteresis":
                    continue
                k = (f - a["frame"]) / n
                p = next((p for p in players.get(f, []) if p["track_id"] == a["owner"]), None)
                x, y = (p["foot_x"], p["foot_y"]) if p else (a["x"] + k * (b["x"] - a["x"]),
                                                             a["y"] + k * (b["y"] - a["y"]))
                # A filled frame replaces a suspicious detection (the penalty spot).
                rows[f] = {"t": t, "frame": f, "x": x, "y": y, "conf": 0.0, "source": "possession",
                           "suspicious": False, "owner": a["owner"], "owner_raw": a["owner"],
                           "candidate": -1}
                fills += 1
            if fills and tw.window.owns(b["t"] - 1e-9):
                self.gaps_filled += 1

        out = [rows[f] for f in sorted(rows)]
        for r in out:
            if tw.window.owns(r["t"]):
                if r["source"] == "possession":
                    self.filled += 1
                elif r["source"] == "hysteresis":
                    pass
                elif r["suspicious"]:
                    self.suspicious += 1
                else:
                    self.detected += 1
        self.preferred_moving += stats["preferred_moving"]
        self.hysteresis_frames += sum(1 for r in out if r["source"] == "hysteresis" and tw.window.owns(r["t"]))

        # 3) Anchor to carry to the next window: the last real detection in the ownership range
        #    (even if suspicious; the next window re-evaluates the candidate's state).
        owned = [r for r in out if r["source"] == "detected" and r["t"] < tw.window.commit_end]
        ctx.state["ball_anchor"] = owned[-1] if owned else anchor
        return {"ball": out}

    def summary(self, frames: int) -> dict[str, Any]:
        return {
            "params": self.params,
            "detected_frames": self.detected,          # trusted (moving candidate) detection
            "suspicious_frames": self.suspicious,      # only a static candidate existed, flagged
            "filled_frames": self.filled,
            "hysteresis_frames": self.hysteresis_frames,
            "gaps_filled": self.gaps_filled,
            "preferred_moving_frames": self.preferred_moving,
            "ball_ratio_detected": round((self.detected + self.suspicious) / frames, 4) if frames else 0.0,
            "ball_ratio_trusted": round(self.detected / frames, 4) if frames else 0.0,
            "ball_ratio_with_fill": round((self.detected + self.filled) / frames, 4) if frames else 0.0,
        }
