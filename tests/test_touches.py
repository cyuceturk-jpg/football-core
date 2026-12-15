"""touches.py (real touch), names.py (player name) and scripts/eval_passes.py."""
import sys
from pathlib import Path

from futbol.names import color_name, short
from futbol.passes import drop_bounces
from futbol.touches import find_kinks, is_flyby, nearest_body, touch_owners, velocity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_passes import evaluate  # noqa: E402

BOX = (190.0, 100.0, 210.0, 160.0)                    # a player 60 pixels tall, foot (200, 160)


def straight(frames, x0, y0, vx, vy):
    return {f: (x0 + vx * (f - frames[0]), y0 + vy * (f - frames[0])) for f in frames}


def test_velocity_compensates_camera_pan():
    det = straight(range(5), 100.0, 100.0, 15.0, 0.0)  # 15 px/frame in the image
    cams = {f: (1, 0, 5.0, 0, 1, 0) for f in range(5)}  # the camera moves 5 px/frame
    assert velocity(det, cams, 0, 4) == (10.0, 0.0)


def test_ball_flying_past_is_not_a_touch():
    det = straight(range(30), 50.0, 150.0, 10.0, 0.0)  # passes straight by the player's foot
    boxes = {f: {7: BOX} for f in range(30)}
    kinks = find_kinks(det, {}, boxes, fps=25)
    assert kinks == []
    assert is_flyby({"owner": 7, "start": 13, "end": 16}, det, {}, kinks, fps=25)
    # A long proximity (dribbling) is not eliminated whatever the speed.
    assert not is_flyby({"owner": 7, "start": 5, "end": 25}, det, {}, kinks, fps=25)


def test_header_is_a_touch_even_when_far_from_feet():
    det = straight(range(11), 100.0, 105.0, 10.0, 0.0)                # arrives at head height
    det.update(straight(range(11, 22), 190.0, 105.0, -10.0, -3.0))    # comes back
    boxes = {f: {7: BOX} for f in range(22)}
    kinks = find_kinks(det, {}, boxes, fps=25)
    assert [k["owner"] for k in kinks] == [7]
    frames = sorted(det)
    owners = touch_owners(frames, [-1] * len(frames), det, boxes, kinks)
    assert owners[kinks[0]["frame"]] == 7
    assert not is_flyby({"owner": 7, "start": 10, "end": 11}, det, {}, kinks, fps=25)


def test_nearest_body_prefers_box_over_feet():
    other = (230.0, 40.0, 250.0, 100.0)                # foot near the ball, box far away
    assert nearest_body((210.0, 105.0), {1: other, 2: BOX}, 0.2) == 2
    assert nearest_body((600.0, 600.0), {1: other, 2: BOX}, 0.2) == -1


def test_color_names():
    assert color_name((247, 126, 133)) == "White"
    assert color_name((130, 124, 124)) == "Navy"
    assert color_name((120, 150, 155)) == "Red"
    assert short("Red Player12") == "Red P12"


def test_evaluate_matches_by_position_not_track_id():
    truth = [{"kick_frame": "100", "receive_frame": "130", "from_x": "10", "from_y": "10", "from_h": "50",
              "to_x": "500", "to_y": "10", "to_h": "50", "optional": "0"}]
    track = {41: {100: (12.0, 11.0)}, 77: {130: (505.0, 12.0)}, 5: {130: (900.0, 12.0)}}
    good = {"frame_start": "90", "frame_end": "150", "from_track": "41", "to_track": "77"}
    wrong = {"frame_start": "100", "frame_end": "130", "from_track": "41", "to_track": "5"}
    r = evaluate([good, wrong], truth, track)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0) and r["precision"] == 0.5 and r["recall"] == 1.0


def test_drop_bounces_removes_jitter_but_keeps_real_one_touch_return():
    sp = [{"owner": 1, "start": 0, "end": 10}, {"owner": 2, "start": 11, "end": 12},
          {"owner": 1, "start": 13, "end": 30}]
    t_of = {f: f / 25 for f in range(31)}
    near = {(10, 1): (10.0, 10.0), (11, 2): (11.0, 10.0)}
    assert [s["owner"] for s in drop_bounces(sp, near, t_of, set(), 25)] == [1, 1]       # the direction did not change
    assert [s["owner"] for s in drop_bounces(sp, near, t_of, {(11, 2)}, 25)] == [1, 2, 1]  # a real touch
    far = {(10, 1): (10.0, 10.0), (11, 2): (80.0, 10.0)}                                  # 140 m, 0.12 s
    assert [s["owner"] for s in drop_bounces(sp, far, t_of, {(11, 2)}, 25)] == [1, 1]
