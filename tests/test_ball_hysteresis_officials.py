"""Ball hysteresis (ball.py) and off-pitch official exclusion (radar.py)."""
import math

import numpy as np

from futbol.ball import BallPossessionStage
from futbol.pipeline import Context, TableWindow
from futbol.radar import outside_distance, outside_officials, track_roles
from futbol.stream.window import Window


def _det(f, x, y, conf, weak):
    return {"t": f / 25, "frame": f, "cls": "ball", "conf": conf, "x1": x - 4, "y1": y - 4,
            "x2": x + 4, "y2": y + 4, "weak": weak, "role": ""}


def _play(hysteresis, **kw):
    # The trusted ball advances 20 px/frame over frames 0-5; frame 6 has only weak candidates:
    # one at the expected place (x=320), one far away.
    dets = [_det(f, 200 + 20 * f, 500, 0.6, False) for f in range(6)]
    dets += [_det(6, 320, 500, 0.12, True), _det(6, 1500, 200, 0.14, True)]
    tb = {"frames": [{"t": f / 25, "frame": f} for f in range(8)], "frame_quality": [], "camera": [],
          "detections": dets, "tracks": []}
    st = BallPossessionStage(2.5, 1.0, window_overlap_s=5, hysteresis=hysteresis, **kw)
    w = Window(0, 0, 1e9, -math.inf, math.inf)
    return {r["frame"]: r for r in st.process(TableWindow(w, tb), Context(ring=None))["ball"]}


def test_hysteresis_accepts_weak_candidate_near_reliable_ball():
    rows = _play(True)
    assert rows[6]["source"] == "hysteresis" and abs(rows[6]["x"] - 320) < 1
    assert not rows[6]["suspicious"]


def test_hysteresis_off_ignores_weak_candidates():
    assert 6 not in _play(False)


def test_hysteresis_rejects_far_weak_candidate():
    dets_far = _play(True, hyst_px=5.0, hyst_speed_px=1.0)
    assert 6 not in dets_far or abs(dets_far[6]["x"] - 1500) > 1


def test_outside_distance_and_officials():
    assert np.allclose(outside_distance(np.array([50.0, -3.0, 110.0]), np.array([30.0, 10.0, 70.0])),
                       [0.0, 3.0, math.hypot(5.0, 2.0)])
    rows = ([{"t": i, "track_id": 1, "px": 50.0, "py": 70.5} for i in range(10)]      # 2.5 m outside
            + [{"t": i, "track_id": 2, "px": 50.0, "py": 69.0} for i in range(10)]    # 1 m outside the line
            + [{"t": i, "track_id": 3, "px": 50.0, "py": 72.0} for i in range(10)])   # player role
    roles = {1: "referee", 2: "referee", 3: "player"}
    out = outside_officials(roles, rows, margin_m=2.0)
    assert [o["track_id"] for o in out] == [1]       # the assistant referee (2) stays in, the player is untouched
    assert track_roles({"track_id": [1, 1, 2], "role": ["referee", "referee", ""]}) == {1: "referee"}


def _static_ball(unflag_near):
    # The ball stays in place for 6 frames (static candidate); a player stands right at its foot.
    dets = [_det(f, 400, 468, 0.5, False) for f in range(6)]
    trk = [{"t": f / 25, "frame": f, "track_id": 7, "x1": 380, "y1": 420, "x2": 410, "y2": 470,
            "foot_x": 395, "foot_y": 470, "conf": 0.9} for f in range(6)]
    tb = {"frames": [{"t": f / 25, "frame": f} for f in range(6)], "frame_quality": [], "camera": [],
          "detections": dets, "tracks": trk}
    st = BallPossessionStage(2.5, 1.0, window_overlap_s=5, unflag_near=unflag_near)
    w = Window(0, 0, 1e9, -math.inf, math.inf)
    return st.process(TableWindow(w, tb), Context(ring=None))["ball"]


def test_static_ball_at_player_feet_is_not_suspicious_only_when_rule_on():
    assert all(r["suspicious"] for r in _static_ball(None))
    on = _static_ball(0.5)
    assert on and not any(r["suspicious"] for r in on) and on[0]["owner"] == 7


def _team_tables():
    """4 white, 4 dark tracks; track 20 is dark but has an ambiguous (mid-tone) colour in the middle; track 30 has the referee role, white."""
    import itertools

    rows, trk = [], []
    spec = {i: (245.0, 0) for i in range(4)} | {i: (130.0, 0) for i in range(4, 8)}
    for tid, (L, _) in spec.items():
        for f in range(100):
            rows.append({"t": f / 25, "frame": f, "track_id": tid, "L": L, "a": 125.0, "b": 128.0, "n": 50})
            trk.append({"t": f / 25, "frame": f, "track_id": tid, "role": "player"})
    for f in range(100):          # track 20: dark, frames 30-70 an ambiguous tone (equally far from A and B)
        L = 188.0 if 30 <= f < 70 else 130.0
        rows.append({"t": f / 25, "frame": f, "track_id": 20, "L": L, "a": 125.0, "b": 128.0, "n": 50})
        trk.append({"t": f / 25, "frame": f, "track_id": 20, "role": "player"})
        rows.append({"t": f / 25, "frame": f, "track_id": 30, "L": 245.0 if f % 50 < 25 else 130.0,
                     "a": 125.0, "b": 128.0, "n": 50})
        trk.append({"t": f / 25, "frame": f, "track_id": 30, "role": "referee"})
    return {"appearance": rows, "tracks": trk}


def _team_run(**kw):
    from futbol.team import TeamStage

    st = TeamStage(k=2, min_tracks=6, **kw)
    w = Window(0, 0, 1e9, -math.inf, math.inf)
    res = st.process(TableWindow(w, _team_tables()), Context(ring=None))
    return st, res


def test_team_referee_role_and_ambiguous_color_do_not_cause_switches():
    st_old, _ = _team_run(referee_role_other=False, ambiguous_margin=0)
    assert st_old.switches >= 2                 # the referee flips between white/dark + the ambiguous-colour track
    st, res = _team_run()
    assert st.switches == 0
    tf = {(r["track_id"], r["frame"]): r["team"] for r in res["team_frames"]}
    assert all(tf[(30, f)] == 2 for f in range(100))          # referee role: other
    assert len({tf[(20, f)] for f in range(100)}) == 1        # the track keeps its team under an ambiguous colour
