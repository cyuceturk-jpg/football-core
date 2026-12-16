import json

import numpy as np

from futbol.io.sink import ParquetSink
from futbol.team_vote import max_iou, team_frames_voted, vote_labels


def _changes(a):
    return int((np.diff(a) != 0).sum())


def test_isolated_wrong_frames_are_voted_away():
    t = np.arange(100) / 25
    lab = np.zeros(100, int); lab[[20, 21, 22, 50, 70, 71]] = 1            # short wrong runs inside team A
    out = vote_labels(t, lab, np.ones(100))
    assert (out == 0).all()


def test_real_change_follows_after_the_hysteresis_delay():
    t = np.arange(200) / 25
    lab = np.r_[np.zeros(100, int), np.ones(100, int)]                      # a real switch at 4 s
    out = vote_labels(t, lab, np.ones(200), window_s=1.0, switch_share=0.7)
    assert _changes(out) == 1 and out[0] == 0 and out[-1] == 1
    first = int(np.flatnonzero(out == 1)[0])
    assert 100 < first < 100 + 25                                           # follows within about a second


def test_zero_weight_samples_are_ignored():
    t = np.arange(130) / 25
    lab = np.r_[np.zeros(40, int), np.ones(50, int), np.zeros(40, int)]    # a 2 s block of wrong colours (overlap) ...
    w = np.r_[np.ones(40), np.zeros(50), np.ones(40)]                      # ... that carries no weight
    assert (vote_labels(t, lab, w) == 0).all()
    assert vote_labels(t, lab, np.ones(130)).max() == 1                    # with weight, it would have changed the label


def test_no_weight_anywhere_keeps_a_label():
    t = np.arange(10) / 25
    out = vote_labels(t, np.array([1] * 10), np.zeros(10))
    assert len(out) == 10 and set(out) <= {0, 1, 2}


def _run(tmp_path, overlapping: bool):
    """Two tracks, 80 frames. Track 1 is white (A, Lab ~ [177,133,109]) with a navy-looking block of 20 frames
    that is caused by overlap with track 2 (navy, B, Lab ~ [91,137,96])."""
    sink = ParquetSink(tmp_path)
    app, trk = [], []
    for f in range(80):
        bad = 30 <= f < 50
        app.append({"t": f / 25, "frame": f, "track_id": 1, "L": 91.0 if bad else 177.0, "a": 137.0 if bad else 133.0,
                    "b": 96.0 if bad else 109.0, "n": 100})
        app.append({"t": f / 25, "frame": f, "track_id": 2, "L": 91.0, "a": 137.0, "b": 96.0, "n": 100})
        x2 = 100 if (bad and overlapping) else 300
        trk.append({"t": f / 25, "frame": f, "track_id": 1, "x1": 100.0, "y1": 0.0, "x2": 140.0, "y2": 100.0})
        trk.append({"t": f / 25, "frame": f, "track_id": 2, "x1": float(x2), "y1": 0.0, "x2": float(x2 + 40), "y2": 100.0})
    sink.write("appearance", 0, app); sink.write("tracks", 0, trk)
    (tmp_path / "report.json").write_text(json.dumps({"team": {"params": {"other_dist": 22.0, "ambiguous_margin": 16.0,
        "use_other_clusters": True}, "clusters": [{"center_Lab": [91, 137, 96]}, {"center_Lab": [177, 133, 109]}]}}))
    return tmp_path


def test_team_frames_voted_end_to_end(tmp_path):
    run = _run(tmp_path, overlapping=True)
    iou = max_iou(run)
    assert iou[(40, 1)] > 0.9 and iou[(10, 1)] == 0.0
    tf = team_frames_voted(run, 1.0, 0.7, 0.3)
    team = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
    assert all(team[(f, 1)] == 0 for f in range(80))                       # white player stays A through the overlap
    assert all(team[(f, 2)] == 1 for f in range(80))                       # navy player stays B (A is the lighter shirt)


def test_team_vote_is_off_without_window_or_clusters(tmp_path):
    run = _run(tmp_path, overlapping=False)
    assert team_frames_voted(run, 0.0) is None
    (run / "report.json").write_text("{}")
    assert team_frames_voted(run) is None
