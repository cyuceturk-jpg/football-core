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
    assert get_palette().name == "contrast"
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
    assert p.parse_args([]).palette == "contrast"
    assert p.parse_args(["--palette", "kit"]).palette == "kit"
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
