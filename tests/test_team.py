"""team.py: shirt-colour clustering, stability of A/B across windows, majority vote."""
import math

import numpy as np

from futbol.pipeline import Context, TableWindow
from futbol.stream.window import Window
from futbol.team import OTHER, TEAM_A, TEAM_B, TeamStage, fit_teams, torso_color

WHITE, RED, YELLOW, DARK = (235, 127, 136), (122, 150, 155), (136, 120, 165), (50, 128, 133)


def _rows(spec, t0, t1, fps=5, rng=None):
    """spec: {track_id: Lab colour}. For each track, noisy colour rows in the range [t0, t1)."""
    rng = rng or np.random.default_rng(0)
    out = []
    for k in range(int(round(t0 * fps)), int(round(t1 * fps))):
        t = k / fps
        for tid, c in spec.items():
            L, a, b = np.array(c) + rng.normal(0, [6, 2, 2])
            out.append({"t": t, "frame": k, "track_id": tid, "L": L, "a": a, "b": b, "n": 30})
    return out


def _win(i, start, end, cs, ce, rows):
    return TableWindow(Window(i, start, end, cs, ce), {"appearance": rows})


def test_fit_teams_finds_two_heavy_clusters():
    x = np.array([WHITE] * 8 + [RED] * 9 + [YELLOW, DARK], float)
    x += np.random.default_rng(1).normal(0, 3, x.shape)
    c, clusters = fit_teams(x, np.full(len(x), 50.0))
    assert c[0, 0] > c[1, 0]                                # A is the lighter colour (white)
    assert np.allclose(c[0], WHITE, atol=6) and np.allclose(c[1], RED, atol=6)


def test_team_stage_stable_across_windows_and_majority_vote():
    spec = {i: WHITE for i in range(6)} | {i: RED for i in range(6, 12)} | {20: YELLOW, 21: DARK}
    st, ctx = TeamStage(), Context(ring=None)
    out0 = st.process(_win(0, 0, 30, -math.inf, 25, _rows(spec, 0, 30)), ctx)["teams"]
    team0 = {r["track_id"]: r["team"] for r in out0}
    assert {team0[i] for i in range(6)} == {TEAM_A}
    assert {team0[i] for i in range(6, 12)} == {TEAM_B}
    assert team0[20] == OTHER and team0[21] == OTHER

    # Window 2: track 3 looks red for a few frames (overlap/confusion) but the majority stays white;
    # the centres are not re-learned, the A/B names do not change.
    rows = _rows(spec, 25, 55)
    for r in rows:
        if r["track_id"] == 3 and r["t"] < 28:
            r["L"], r["a"], r["b"] = RED
    out1 = st.process(_win(1, 25, 55, 25, math.inf, rows), ctx)["teams"]
    team1 = {r["track_id"]: r["team"] for r in out1}
    assert team1[3] == TEAM_A and team1[7] == TEAM_B
    votes = {r["track_id"]: r["votes"] for r in out1}
    assert votes[0] == 55 * 5                                # the overlap was not counted twice


def test_torso_color_ignores_grass():
    img = np.zeros((100, 60, 3), np.uint8)
    img[:] = (40, 140, 50)                                   # grass
    img[20:50, 20:40] = (200, 30, 30)                        # red shirt (part of the torso)
    lab, n = torso_color(img, (0, 0, 60, 100))
    assert n == 20 * 30 and lab[1] > 160                     # high a*: red


def test_switch_inside_track_is_flagged_and_per_frame_team_follows():
    """If the tracker mixes up two players (track 0: white first, then red) the team per frame
    changes and a 'team_switches' record is written; a one-frame mix-up does not count as a change."""
    spec = {i: WHITE for i in range(1, 7)} | {i: RED for i in range(7, 13)} | {0: WHITE}
    rows = _rows(spec, 0, 30)
    for r in rows:
        if r["track_id"] == 0 and r["t"] >= 10:
            r["L"], r["a"], r["b"] = RED
        if r["track_id"] == 1 and r["frame"] == 50:          # one-frame mix-up
            r["L"], r["a"], r["b"] = RED
    st, ctx = TeamStage(), Context(ring=None)
    out = st.process(_win(0, 0, 30, -math.inf, math.inf, rows), ctx)
    pf = {(r["track_id"], r["frame"]): r["team"] for r in out["team_frames"]}
    assert pf[(0, 10)] == TEAM_A and pf[(0, 120)] == TEAM_B
    assert pf[(1, 50)] == TEAM_A
    sw = out["team_switches"]
    assert len(sw) == 1 and sw[0]["track_id"] == 0 and abs(sw[0]["t"] - 10) <= 1.0


def test_assign_other_cluster_wins_when_closer():
    from futbol.team import OTHER, assign

    centers = np.array([[245.0, 126, 132], [130.0, 124, 125]])     # white A, navy B
    yellow = np.array([[131.0, 121, 156]])                          # referee cluster
    dull_yellow = np.array([[139.0, 126, 145]])                     # an assistant referee cut off at the edge
    assert assign(dull_yellow, centers, 22.0)[0] == 1               # old behaviour: B
    assert assign(dull_yellow, centers, 22.0, yellow)[0] == OTHER   # new: other
    navy = np.array([[128.0, 124, 126]])
    assert assign(navy, centers, 22.0, yellow)[0] == 1              # the real navy stays B
