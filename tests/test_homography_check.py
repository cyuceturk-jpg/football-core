"""scripts/homography_check.py: check drawing and the centre-circle end point calculation."""
import importlib.util
from pathlib import Path

import numpy as np

from futbol.radar import project

_spec = importlib.util.spec_from_file_location(
    "homography_check", Path(__file__).resolve().parents[1] / "scripts" / "homography_check.py")
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)

# Synthetic camera with perspective: pitch metres -> pixels
H = np.array([[14.0, -3.0, 300.0], [0.2, 6.0, 250.0], [0.0, 0.004, 1.0]])


def _pt(pitch):
    return {"pitch": list(pitch), "image": [float(v) for v in project(H, np.array([pitch], float))[0]]}


def _circle_extreme(side):
    a = np.linspace(0, 2 * np.pi, 36000, endpoint=False)
    im = project(H, np.c_[52.5 + 9.15 * np.cos(a), 34 + 9.15 * np.sin(a)])
    j = np.argmin(im[:, 0]) if side == "L" else np.argmax(im[:, 0])
    return im[j]


def test_refine_circle_extremes_recovers_tangent_points():
    pts = [_pt(p) for p in ([52.5, 0], [52.5, 68], [16.5, 13.84], [52.5, 34], [16.5, 54.16])]
    for side, guess in (("L", [43.35, 34.0]), ("R", [61.65, 34.0])):
        pts.append({"pitch": guess, "image": list(_circle_extreme(side))})
    out = hc.refine_circle_extremes(pts, [(5, "L"), (6, "R")])
    for i, side in ((5, "L"), (6, "R")):
        got = project(H, np.array([out[i]["pitch"]], float))[0]
        assert np.linalg.norm(got - _circle_extreme(side)) < 1.0
    assert pts[5]["pitch"] == [43.35, 34.0]          # the input did not change


def test_draw_reports_small_error_for_exact_points():
    pts = [_pt(p) for p in ([52.5, 0], [52.5, 68], [16.5, 13.84], [52.5, 34], [88.5, 54.16])]
    img, errs = hc.draw(np.zeros((1080, 1920, 3), np.uint8), {"points": pts})
    assert img.shape == (1080, 1920, 3) and img.any()
    assert max(errs) < 1e-3


def test_landmark_tiles_crops_visible_points():
    t, where = hc.landmark_tiles(np.zeros((1080, 1920, 3), np.uint8), H)
    assert "orta_nokta" in where and t is not None and t.shape[1] == 3 * 400
    x0, y0 = where["orta_nokta"]
    x, y = project(H, np.array([[52.5, 34.0]]))[0]
    assert x0 <= x < x0 + 100 and y0 <= y < y0 + 100
