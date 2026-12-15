"""radar.py: homography from hand-set points and frame-to-frame propagation with camera motion."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from futbol.radar import build_radar, homography_from_points, project

# A known homography (pitch metres -> pixels) and 4 points generated from it
H_TRUE = np.array([[14.0, -3.0, 200.0], [0.5, 9.0, 250.0], [0.0005, 0.004, 1.0]])
PITCH = np.array([[52.5, 0.0], [52.5, 68.0], [16.5, 13.84], [61.65, 34.0]])


def test_homography_from_points_recovers_known_h():
    img = project(H_TRUE, PITCH)
    H = homography_from_points([{"image": i.tolist(), "pitch": p.tolist()} for i, p in zip(img, PITCH)])
    q = np.array([[30.0, 20.0], [90.0, 60.0]])
    assert np.allclose(project(H, q), project(H_TRUE, q), atol=1e-6)


def test_build_radar_follows_camera_pan_and_stops_at_cut(tmp_path):
    img = project(H_TRUE, PITCH)
    pts = tmp_path / "p.yaml"
    pts.write_text(yaml.safe_dump({"frame": 0, "points": [
        {"image": i.tolist(), "pitch": p.tolist()} for i, p in zip(img, PITCH)]}))
    # The camera moves 5 px left every frame (content moves left in the image, not right); a cut at frame 4.
    cam, trk = [], []
    foot0 = project(H_TRUE, np.array([[40.0, 30.0]]))[0]
    for f in range(6):
        cam.append({"t": f / 25, "frame": f, "a": 1.0, "b": 0.0, "tx": -5.0 if f else 0.0, "c": 0.0, "d": 1.0,
                    "ty": 0.0, "inliers": 1.0, "reset": f in (0, 4)})
        # A player standing on the pitch: moves opposite to the camera in the image
        trk.append({"t": f / 25, "frame": f, "track_id": 7, "foot_x": foot0[0] - 5.0 * f, "foot_y": foot0[1]})
    for name, rows in (("camera", cam), ("tracks", trk)):
        (tmp_path / name).mkdir()
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / name / "part-00000.parquet")
    s = build_radar(tmp_path, pts)
    assert s["frames_with_h"] == 4 and s["lost_at_s"] == 4 / 25
    r = pq.read_table(tmp_path / "radar").to_pydict()
    assert r["frame"] == [0, 1, 2, 3]
    assert np.allclose(r["px"], 40.0, atol=1e-6) and np.allclose(r["py"], 30.0, atol=1e-6)


def _shift(dx):
    return np.array([[1.0, 0, dx], [0, 1.0, 0], [0, 0, 1.0]])


def _setup(tmp_path, n, true_dx, meas_dx, resets=(0,), key_frames=(0,)):
    """The camera really moves true_dx every frame, the camera stage measures meas_dx (drift = difference)."""
    true_H = {f: _shift(true_dx * f) @ H_TRUE for f in range(n)}
    pts = lambda f: [{"image": i.tolist(), "pitch": p.tolist()} for i, p in zip(project(true_H[f], PITCH), PITCH)]
    cfg = {"frame": key_frames[0], "points": pts(key_frames[0]),
           "keyframes": [{"frame": k, "points": pts(k)} for k in key_frames[1:]]}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    foot = lambda f: project(true_H[f], np.array([[40.0, 30.0]]))[0]
    cam = [{"t": f / 25, "frame": f, "a": 1.0, "b": 0.0, "tx": meas_dx if f else 0.0, "c": 0.0, "d": 1.0,
            "ty": 0.0, "inliers": 1.0, "reset": f in resets} for f in range(n)]
    trk = [{"t": f / 25, "frame": f, "track_id": 7, "foot_x": foot(f)[0], "foot_y": foot(f)[1]} for f in range(n)]
    for name, rows in (("camera", cam), ("tracks", trk)):
        (tmp_path / name).mkdir()
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / name / "part-00000.parquet")
    return tmp_path / "p.yaml"


def test_keyframes_remove_accumulated_drift(tmp_path):
    # The measured shift is 1 px less than the truth per frame: 20 px accumulate over 20 frames.
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    p = _setup(tmp_path / "a", 21, -5.0, -4.0)
    build_radar(tmp_path / "a", p)
    only_first = np.array(pq.read_table(tmp_path / "a" / "radar").to_pydict()["px"])
    p = _setup(tmp_path / "b", 21, -5.0, -4.0, key_frames=(0, 20))
    s = build_radar(tmp_path / "b", p)
    with_key = np.array(pq.read_table(tmp_path / "b" / "radar").to_pydict()["px"])
    assert s["keyframes"] == [0, 20]
    assert abs(with_key[20] - 40.0) < 1e-4 and abs(only_first[20] - 40.0) > 0.5     # fully corrected at the end
    assert abs(with_key[10] - 40.0) < 0.2 * abs(only_first[10] - 40.0)               # drift spread in the middle
    assert s["drift_at_keyframes"]["20"]["median_m"] > 0.5                           # drift measured


def test_keyframe_after_cut_restarts_radar(tmp_path):
    p = _setup(tmp_path, 10, -5.0, -5.0, resets=(0, 4), key_frames=(0, 7))
    s = build_radar(tmp_path, p)
    r = pq.read_table(tmp_path / "radar").to_pydict()
    # 0-3 forward, 4-7 backward from keyframe 7, 8-9 forward; the H of cut frame 4 is found by backward propagation
    assert r["frame"] == list(range(10))
    assert np.allclose(r["px"], 40.0, atol=1e-4) and np.allclose(r["py"], 30.0, atol=1e-4)
    assert "7" not in s["drift_at_keyframes"]          # because of the cut the forward chain did not reach 7
