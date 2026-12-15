"""Colour palettes: the two palettes, role colours and the palette-driven player names."""
import argparse

import pytest

from futbol import colors
from futbol.colors import PALETTES, REFEREE_HEX, KEEPER_HEX, add_palette_arg, get_palette, set_palette, team_hex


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
        assert team_hex(2, "referee") == REFEREE_HEX == team_hex(2)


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
