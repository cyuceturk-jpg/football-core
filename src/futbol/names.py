"""Readable names for tracks: "Blue Player1", "Red Player3".

The team name comes from the chosen palette (futbol.colors: contrast = Blue/Red, kit = White/Blue); the number comes
from the order in which the track first appears within the team. The keeper and the referee are
"other" in team separation, so they get the name "Other".

Limit: the name is given to a TRACK, not to a real player. When tracking breaks, the same player gets
a new number (no shirt-number reading or identity matching yet). It is not a shirt number.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from futbol.colors import get_palette
from futbol.io.sink import read_run_table
from futbol.overrides import apply_team_frames, for_run


def color_name(lab: tuple[float, float, float]) -> str:
    """OpenCV 8-bit Lab (L 0-255, a and b centred on 128) -> shirt colour name."""
    lum, a, b = float(lab[0]), float(lab[1]) - 128, float(lab[2]) - 128
    chroma = (a * a + b * b) ** 0.5
    if lum >= 180 and chroma < 20:
        return "White"
    if a >= 15:
        return "Red" if b < a + 15 else "Orange"
    if b >= 25:
        return "Yellow"
    if a <= -15:
        return "Green"
    if b <= -3 and lum < 190:
        return "Navy" if lum < 150 else "Blue"
    return "Black" if lum < 80 else "Gray"


def player_names(run_dir: str | Path) -> dict[int, str]:
    """{track: name}. Empty if the team table is missing."""
    tf = apply_team_frames(run_dir, read_run_table(run_dir, "team_frames"))    # keepers / referees -> "Other"
    ignored = for_run(run_dir).ignore
    trk = read_run_table(run_dir, "tracks")
    if not tf or not trk:
        return {}
    team_at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
    votes: dict[int, list[int]] = {}
    for i, t in zip(tf["track_id"], tf["team"]):
        votes.setdefault(int(i), []).append(int(t))
    team_of = {i: int(np.bincount(v).argmax()) for i, v in votes.items()}

    # Team names come from the chosen palette (futbol.colors), not from the measured shirt colour.
    label = {**get_palette().names, 2: "Other"}

    first: dict[int, tuple[int, float]] = {}
    for f, i, x in zip(trk["frame"], trk["track_id"], trk["foot_x"]):
        if int(i) not in first or (f, x) < first[int(i)]:
            first[int(i)] = (int(f), float(x))
    count: dict[int, int] = {}
    names = {}
    for i in sorted(first, key=lambda i: first[i]):
        if i in ignored:
            continue
        t = team_of.get(i)
        if t is None:
            continue
        count[t] = count.get(t, 0) + 1
        names[i] = f"{label[t]} Player{count[t]}"
    return names


def short(name: str) -> str:
    """Short label for drawing on video: "White Player1" -> "White P1"."""
    return name.replace("Player", "P")
