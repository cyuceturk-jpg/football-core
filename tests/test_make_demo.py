"""scripts/make_demo.py: grouping the table by frame and projecting the ball onto the pitch."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "make_demo", Path(__file__).resolve().parents[1] / "scripts" / "make_demo.py")
md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md)


def test_group_by_frame():
    g = md.group_by_frame({"frame": [0, 0, 3], "track_id": [1, 2, 1]})
    assert sorted(g) == [0, 3] and len(g[0]) == 2 and g[3][0]["track_id"] == 1
    assert md.group_by_frame(None) == {}


def test_ball_on_pitch_inverts_homography():
    H = np.array([[10.0, 1.0, 100.0], [0.5, 8.0, 50.0], [0.0, 0.001, 1.0]])   # pitch m -> pixels
    p = H @ np.array([30.0, 20.0, 1.0])
    hrow = [{f"h{i}{j}": H[i, j] for i in range(3) for j in range(3)}]
    xy = md.ball_on_pitch([{"x": p[0] / p[2], "y": p[1] / p[2]}], hrow)
    np.testing.assert_allclose(xy, (30.0, 20.0), atol=1e-6)
    assert md.ball_on_pitch([], hrow) is None
