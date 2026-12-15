"""Colour palettes for team markers, player names and the pitch background.

Two palettes are defined; the CLIs pick one with `--palette contrast|kit` (default: kit).

  contrast  Team A blue, Team B red (names "Blue" / "Red"): maximum separation on screen, whatever the real kits.
  kit       Team A white with a dark outline, Team B navy (names "White" / "Blue"), green pitch background in the
            radar and the heat maps: it looks like the real kits of the demo clip.

The referee is yellow and the goalkeeper grey in both palettes. Colours are stored as "#rrggbb"; the
`*_rgb` helpers return (r, g, b) tuples (frames are RGB).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

REFEREE_HEX = "#f2c200"
KEEPER_HEX = "#9aa3ad"
NEUTRAL_HEX = "#dfe6ea"     # "other" track that is neither referee nor goalkeeper: drawn as a ring, never filled
OUTLINE_HEX = "#1f2933"


@dataclass(frozen=True)
class Palette:
    name: str
    fill: dict[int, str]        # team -> marker fill (0 = A, 1 = B)
    accent: dict[int, str]      # team -> colour for bars / card borders (must be visible on white)
    names: dict[int, str]       # team -> colour name used in player names ("Blue Player1")
    pitch_bg: str               # radar / heat-map background
    pitch_line: str             # radar / heat-map pitch lines
    heat_base: tuple[int, int, int]   # heat map: colour at zero density (RGB)
    heat_line: tuple[int, int, int]   # heat map: pitch line colour (RGB)


PALETTES: dict[str, Palette] = {
    "contrast": Palette(
        name="contrast",
        fill={0: "#2f6fdb", 1: "#d62828"}, accent={0: "#2f6fdb", 1: "#d62828"}, names={0: "Blue", 1: "Red"},
        pitch_bg="#eef3ec", pitch_line="#8a978a", heat_base=(238, 243, 236), heat_line=(150, 160, 150)),
    "kit": Palette(
        name="kit",
        fill={0: "#ffffff", 1: "#1d3557"}, accent={0: "#7b8794", 1: "#1d3557"}, names={0: "White", 1: "Blue"},
        pitch_bg="#4d8a4a", pitch_line="#e6f0e3", heat_base=(77, 138, 74), heat_line=(230, 240, 227)),
}
DEFAULT = "kit"
_active = DEFAULT


def set_palette(name: str) -> Palette:
    """Choose the palette used by every helper below (call once, right after argument parsing)."""
    global _active
    if name not in PALETTES:
        raise ValueError(f"unknown palette {name!r}; choose from {sorted(PALETTES)}")
    _active = name
    return PALETTES[name]


def get_palette(name: str | None = None) -> Palette:
    return PALETTES[name or _active]


def add_palette_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--palette", choices=sorted(PALETTES), default=DEFAULT,
                        help="team colours and names: contrast (A blue, B red) or kit (A white, B navy; green pitch)")


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def team_hex(team: int, role: str = "") -> str:
    """Marker fill for a team value (0 / 1 / 2 = other / -1 = unknown); `role` tells the keeper from the referee."""
    pal = get_palette()
    if role == "referee":                 # manual / detector roles win over the team colour
        return REFEREE_HEX
    if role == "goalkeeper":
        return KEEPER_HEX
    if team in pal.fill:
        return pal.fill[team]
    if team == 2:
        # yellow ONLY for role referee, grey ONLY for goalkeeper; any other "other" track is neutral
        return REFEREE_HEX if role == "referee" else KEEPER_HEX if role == "goalkeeper" else NEUTRAL_HEX
    return "#ebebeb"


def is_ring(team: int, role: str = "") -> bool:
    """True for the neutral marker (team "other" and neither referee nor goalkeeper): draw an outline only."""
    return team == 2 and role not in ("referee", "goalkeeper")   # (a team 0 / 1 track with a role is filled)


def team_rgb(team: int, role: str = "") -> tuple[int, int, int]:
    return hex_to_rgb(team_hex(team, role))


def outline_rgb(team: int) -> tuple[int, int, int]:
    """Edge colour of a marker: dark always (it is what makes the white kit visible)."""
    return hex_to_rgb(OUTLINE_HEX)
