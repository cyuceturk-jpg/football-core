"""Fixed-panorama support: config files load, cylindrical model maps known points to pitch metres."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

from futbol.config import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("panorama_homography", ROOT / "scripts" / "panorama_homography.py")
ph = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ph)


def _points():
    cfg = yaml.safe_load((ROOT / "configs/homography/panorama.yaml").read_text())
    ip = np.array([p["image"] for p in cfg["points"]], float)
    pp = np.array([p["pitch"] for p in cfg["points"]], float)
    return cfg, ip, pp


def test_panorama_config_loads_and_broadcast_loader_ignores_it():
    path = ROOT / "configs/panorama.yaml"
    Config.load(path)                                    # the extra `panorama:` block must not break Config.load
    pano = yaml.safe_load(path.read_text())["panorama"]
    x0, y0, x1, y1 = pano["crop"]
    assert x1 > x0 and y1 > y0 and len(pano["tile"]) == 2
    assert len(pano["pitch_polygon"]) >= 3 and "source_note" in pano


def test_points_file_has_cylindrical_model_and_image_size():
    cfg, ip, pp = _points()
    assert cfg["model"] == "cylindrical" and tuple(cfg["image_size"]) == (4096, 1084)
    assert len(ip) == len(pp) >= 12
    assert pp[:, 0].max() <= cfg["pitch_length"] and pp[:, 1].max() <= cfg["pitch_width"]


def test_cylinder_maps_known_point_to_pitch_and_back():
    cfg, ip, pp = _points()
    m = ph.make_model(cfg).fit(ip, pp)
    assert isinstance(m, ph.Cylinder)
    k = int(np.argmin(np.abs(pp - [52.5, 68.0]).sum(1)))   # halfway line x near touchline
    got = m.to_pitch(ip[k:k + 1])[0]
    assert np.hypot(*(got - pp[k])) < 1.5                     # metres; hand-read points are good to about +-1 m
    back = m.to_image(pp[k:k + 1])[0]
    assert np.hypot(*(back - ip[k])) < 40                     # pixels (about 1 m at the near edge)
    assert np.median(ph.errs(m, ip, pp)) < 1.0


def test_cylinder_recovers_synthetic_camera_exactly():
    # Build points from a known cylinder + homography, fit, and predict a held-out point.
    f, cy = 2100.0, 560.0
    H = np.array([[0.045, 0.002, 52.0], [0.0004, 0.080, 20.0], [0.0, 0.0006, 1.0]])
    truth = ph.Cylinder()
    truth.v = np.r_[(H / H[2, 2]).ravel()[:8], f, cy]
    xs, ys = np.meshgrid(np.linspace(300, 3800, 5), np.linspace(250, 700, 4))
    ip = np.c_[xs.ravel(), ys.ravel()]
    pp = truth.to_pitch(ip)
    held = np.array([[2000.0, 400.0]])
    fit = ph.Cylinder().fit(ip, pp)
    assert np.hypot(*(fit.to_pitch(held) - truth.to_pitch(held))[0]) < 0.05
    assert np.allclose(truth.to_image(truth.to_pitch(held)), held, atol=1e-3)   # exact round trip
