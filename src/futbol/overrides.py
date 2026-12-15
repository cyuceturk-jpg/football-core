"""Manual track corrections from the config (`panorama:` block), shared by every stage after the run.

  goalkeeper_tracks  drawn grey and left out of the team statistics (their team becomes "other")
  referee_tracks     drawn yellow and left out of the team statistics
  ignore_tracks      broken / duplicate tracks: removed from the statistics, the radar and every drawing

All three lists default to empty, and then nothing changes. The scripts that take `--config` copy the lists into
`<run>/overrides.json` (`sync`), so the library stages (stats, passes, report, render) read them from the run folder
and always agree with the config that was used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILE = "overrides.json"
KEYS = ("goalkeeper_tracks", "referee_tracks", "ignore_tracks")


@dataclass(frozen=True)
class Overrides:
    goalkeeper: frozenset[int] = frozenset()
    referee: frozenset[int] = frozenset()
    ignore: frozenset[int] = frozenset()

    @property
    def non_team(self) -> frozenset[int]:
        """Tracks that are not outfield players of a team (goalkeeper / referee)."""
        return self.goalkeeper | self.referee


def _from_dict(d: dict[str, Any]) -> Overrides:
    ids = lambda k: frozenset(int(i) for i in (d.get(k) or []))
    return Overrides(ids("goalkeeper_tracks"), ids("referee_tracks"), ids("ignore_tracks"))


def load_config(config: str | Path) -> Overrides:
    """Lists from a panorama config file (missing keys = empty)."""
    import yaml

    return _from_dict((yaml.safe_load(Path(config).read_text()) or {}).get("panorama", {}))


def sync(run_dir: str | Path, config: str | Path | None) -> Overrides:
    """Write the config's lists to <run>/overrides.json and return them (no config file: keep what is there)."""
    if config is None or not Path(config).exists():
        return for_run(run_dir)
    ov = load_config(config)
    data = {"goalkeeper_tracks": sorted(ov.goalkeeper), "referee_tracks": sorted(ov.referee), "ignore_tracks": sorted(ov.ignore)}
    (Path(run_dir) / FILE).write_text(json.dumps(data))
    return ov


def for_run(run_dir: str | Path) -> Overrides:
    f = Path(run_dir) / FILE
    return _from_dict(json.loads(f.read_text())) if f.exists() else Overrides()


def apply_team_frames(run_dir: str | Path, tf: dict[str, list] | None) -> dict[str, list] | None:
    """team_frames with the goalkeeper / referee tracks moved to team 2 ("other"); the input is not modified."""
    ov = for_run(run_dir)
    if not tf or not ov.non_team:
        return tf
    out = dict(tf)
    out["team"] = [2 if int(i) in ov.non_team else t for i, t in zip(tf["track_id"], tf["team"])]
    return out
