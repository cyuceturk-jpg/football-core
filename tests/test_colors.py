"""Colour palettes: the two palettes, role colours and the palette-driven player names."""
import argparse

import pytest

from futbol import colors
from futbol.colors import PALETTES, REFEREE_HEX, KEEPER_HEX, add_palette_arg, get_palette, is_ring, set_palette, team_hex


@pytest.fixture(autouse=True)
def _reset():
    yield
    set_palette(colors.DEFAULT)


def test_palettes_and_default():
    assert set(PALETTES) == {"contrast", "kit"}
    assert get_palette().name == "kit"
    assert PALETTES["contrast"].names == {0: "Blue", 1: "Red"}
    assert PALETTES["kit"].names == {0: "White", 1: "Blue"}
    assert PALETTES["kit"].fill[0] == "#ffffff"


def test_referee_yellow_keeper_grey_in_both():
    for name in PALETTES:
        set_palette(name)
        assert team_hex(2, "goalkeeper") == KEEPER_HEX
        assert team_hex(2, "referee") == REFEREE_HEX
        assert team_hex(2, "") != REFEREE_HEX and team_hex(2, "unassigned") not in (REFEREE_HEX, KEEPER_HEX)
        assert is_ring(2, "unassigned") and not is_ring(2, "goalkeeper") and not is_ring(0)


def test_unknown_palette_rejected():
    with pytest.raises(ValueError):
        set_palette("nope")


def test_cli_argument():
    p = argparse.ArgumentParser()
    add_palette_arg(p)
    assert p.parse_args([]).palette == "kit"
    assert p.parse_args(["--palette", "contrast"]).palette == "contrast"
    with pytest.raises(SystemExit):
        p.parse_args(["--palette", "x"])


def test_other_tracks_classes(tmp_path):
    """Yellow only for role referee; grey for role goalkeeper or > 50 % of the time in a penalty area; the rest neutral."""
    from futbol.io.sink import ParquetSink
    from futbol.radar import colour_roles, other_tracks

    sink = ParquetSink(tmp_path)
    sink.write("teams", 0, [{"track_id": i, "team": 2} for i in (1, 2, 3, 4)] + [{"track_id": 9, "team": 0}])
    sink.write("tracks", 0, [{"frame": f, "track_id": i, "role": r}
                             for f in range(4) for i, r in ((1, "referee"), (2, "goalkeeper"), (3, ""), (4, "player"))])
    rad = []
    for f in range(4):                                           # track 3 sits in the left penalty area, 4 in midfield
        rad += [{"t": f / 5, "frame": f, "track_id": 1, "px": 50.0, "py": 34.0},
                {"t": f / 5, "frame": f, "track_id": 2, "px": 50.0, "py": 34.0},
                {"t": f / 5, "frame": f, "track_id": 3, "px": 5.0, "py": 34.0},
                {"t": f / 5, "frame": f, "track_id": 4, "px": 52.0, "py": 10.0}]
    sink.write("radar", 0, rad)
    assert colour_roles(tmp_path) == {1: "referee", 2: "goalkeeper", 3: "goalkeeper", 4: "unassigned"}
    row = {r["track_id"]: r for r in other_tracks(tmp_path)}
    assert row[3]["goal_area_share"] == 1.0 and row[4]["role"] == "player" and 9 not in row


def test_manual_track_lists(tmp_path):
    """goalkeeper / referee lists: grey / yellow and team "other"; ignore list: excluded; empty lists change nothing."""
    from futbol.io.sink import ParquetSink
    from futbol.overrides import Overrides, apply_team_frames, for_run, load_config, sync
    from futbol.radar import colour_roles, excluded_track_ids

    ParquetSink(tmp_path).write("teams", 0, [{"track_id": i, "team": 0} for i in (1, 2, 3, 4)])
    tf = {"frame": [0, 0, 0, 0], "track_id": [1, 2, 3, 4], "team": [0, 0, 1, 1]}
    assert for_run(tmp_path) == Overrides() and apply_team_frames(tmp_path, tf) is tf and colour_roles(tmp_path) == {}
    assert excluded_track_ids(tmp_path) == set()

    cfg = tmp_path / "c.yaml"
    cfg.write_text("panorama:\n  goalkeeper_tracks: [1]\n  referee_tracks: [3]\n  ignore_tracks: [4]\n")
    assert load_config(cfg).ignore == {4}
    sync(tmp_path, cfg)
    assert apply_team_frames(tmp_path, tf)["team"] == [2, 0, 2, 1] and tf["team"] == [0, 0, 1, 1]
    assert colour_roles(tmp_path) == {1: "goalkeeper", 3: "referee"}
    assert excluded_track_ids(tmp_path) == {4}
    assert team_hex(0, "goalkeeper") == KEEPER_HEX and team_hex(1, "referee") == REFEREE_HEX
