"""passes.py: possession spells, completed pass / turnover distinction, distance and short/long."""
import json

import pyarrow as pa
import pyarrow.parquet as pq

from futbol.passes import classify, detect_passes, spells, write_passes


def test_spells_drop_single_frame_owner_and_join_short_gaps():
    frames = list(range(20))
    owners = [1, 1, 1, -1, 1, 1, 5, -1, 2, 2, 2, 2, -1, -1, -1, -1, -1, -1, 2, 2]
    sp = spells(frames, owners, fps=25)
    # 5's single-frame spell (a ball passing by) does not count; 1's 1-frame gap is joined;
    # 2's 6-frame gap (0.24 s <= 0.4) is joined too.
    assert [(s["owner"], s["start"], s["end"]) for s in sp] == [(1, 0, 5), (2, 8, 19)]


def test_classify():
    assert classify(0, 0) == "completed_pass" and classify(1, 0) == "turnover" and classify(2, 0) == "unclear"


def _w(run, name, rows):
    (run / name).mkdir()
    pq.write_table(pa.Table.from_pylist(rows), run / name / "part-00000.parquet")


def test_detect_passes_end_to_end(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"source": {"fps": 25.0}}))
    # track 1 (A) frames 0-9, ball on its way 10-19 (no owner), track 2 (A) 20-29, then track 3 (B) 60-69 (turnover, 40 m)
    owner = {**{f: 1 for f in range(10)}, **{f: 2 for f in range(20, 30)}, **{f: 3 for f in range(60, 70)}}
    _w(tmp_path, "ball", [{"t": f / 25, "frame": f, "owner": owner.get(f, -1)} for f in range(70)])
    team = {1: 0, 2: 0, 3: 1}
    pos = {1: (10.0, 30.0), 2: (25.0, 30.0), 3: (65.0, 30.0)}
    _w(tmp_path, "team_frames", [{"t": f / 25, "frame": f, "track_id": i, "team": team[i]}
                                 for f in range(70) for i in (1, 2, 3)])
    _w(tmp_path, "tracks", [{"t": f / 25, "frame": f, "track_id": i, "foot_x": 100.0 * i, "foot_y": 500.0}
                            for f in range(70) for i in (1, 2, 3)])
    _w(tmp_path, "radar", [{"t": f / 25, "frame": f, "track_id": i, "px": pos[i][0], "py": pos[i][1]}
                           for f in range(70) for i in (1, 2, 3)])
    ev = detect_passes(tmp_path)
    assert [(e["from_track"], e["to_track"], e["result"], e["length"]) for e in ev] == [
        (1, 2, "completed_pass", "short"), (2, 3, "turnover", "long")]
    assert ev[0]["distance_m_approx"] == 15.0 and ev[1]["distance_m_approx"] == 40.0
    s = write_passes(tmp_path, ev)
    assert s["by_result"] == {"completed_pass": 1, "turnover": 1} and (tmp_path / "passes.csv").exists()


def test_dropped_frame_between_owners_breaks_pass(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"source": {"fps": 25.0}}))
    owner = {**{f: 1 for f in range(10)}, **{f: 2 for f in range(20, 30)}}
    _w(tmp_path, "ball", [{"t": f / 25, "frame": f, "owner": owner.get(f, -1)} for f in range(30)])
    _w(tmp_path, "tracks", [{"t": f / 25, "frame": f, "track_id": i, "foot_x": 1.0, "foot_y": 1.0}
                            for f in range(30) for i in (1, 2)])
    # Frame 15 is not live play (e.g. replay/close-up): the 1 -> 2 pass must not count.
    _w(tmp_path, "frame_quality", [{"t": f / 25, "frame": f, "ok": f != 15} for f in range(30)])
    assert detect_passes(tmp_path) == []
    # If the dropped frame falls outside the spells (frame 25, during player 2's possession) the pass counts.
    import shutil
    shutil.rmtree(tmp_path / "frame_quality")
    _w(tmp_path, "frame_quality", [{"t": f / 25, "frame": f, "ok": f != 25} for f in range(30)])
    assert [(e["from_track"], e["to_track"]) for e in detect_passes(tmp_path)] == [(1, 2)]


def test_write_passes_without_events_removes_stale_part(tmp_path):
    _w(tmp_path, "passes", [{"t": 1.0, "frame": 25}])
    s = write_passes(tmp_path, [])
    assert s["events"] == 0 and not (tmp_path / "passes" / "part-00000.parquet").exists()
