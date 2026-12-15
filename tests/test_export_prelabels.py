"""scripts/export_prelabels.py: evenly spaced frame selection and reading the team centres from the report."""
import importlib.util
import json
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "export_prelabels", Path(__file__).resolve().parents[1] / "scripts" / "export_prelabels.py")
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)


def test_pick_frames_even_and_skips_bad():
    ok = np.ones(100, bool)
    ok[40:60] = False
    f = ep.pick_frames(100, 8, ok)
    assert len(f) == 8 and all(ok[i] for i in f) and f == sorted(f)
    assert f[0] > 0 and f[-1] < 99                  # the first/last frame are not taken
    assert ep.pick_frames(5, 10, None) == [0, 1, 2, 3, 4]


def test_team_centers_lighter_is_a(tmp_path):
    rep = {"team": {"params": {"other_dist": 22.0},
                    "clusters": [{"center_Lab": [120, 150, 150]}, {"center_Lab": [230, 128, 130]},
                                 {"center_Lab": [50, 128, 128]}]}}
    (tmp_path / "report.json").write_text(json.dumps(rep))
    c, other = ep.team_centers(tmp_path)
    assert c[0, 0] == 230 and c[1, 0] == 120 and other == 22.0


def test_coco_box():
    assert ep.to_coco_box((10, 20, 15.5, 40)) == [10.0, 20.0, 5.5, 20.0]
