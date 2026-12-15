"""Manual track corrections from the config (`panorama:` block), shared by every stage after the run.

  goalkeeper_tracks  drawn grey and left out of the team statistics (their team becomes "other")
  referee_tracks     drawn yellow and left out of the team statistics
  ignore_tracks      broken / duplicate tracks: removed from the statistics, the radar and every drawing
  team_overrides     {track: A|B}: the track's team is forced (team_frames and teams tables)
  merge_tracks       [[a, b], ...]: each pair becomes ONE player. The merged track carries the number of the pair member
                     that appears first; distance, time, heat map and radar work as for a single track. A pair whose
                     frames overlap stops with an error, unless it is also listed in `allow_overlap`: then the first
                     track's row wins in the overlapping frames and the other track's rows there are dropped.

All lists default to empty, and then nothing changes. The scripts that take `--config` copy the lists into
`<run>/overrides.json` (`sync`), so the library stages (stats, passes, report, render) read them from the run folder
and always agree with the config that was used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FILE = "overrides.json"
KEYS = ("goalkeeper_tracks", "referee_tracks", "ignore_tracks")
TEAM_ID = {"A": 0, "B": 1}


@dataclass(frozen=True)
class Overrides:
    goalkeeper: frozenset[int] = frozenset()
    referee: frozenset[int] = frozenset()
    ignore: frozenset[int] = frozenset()
    team: dict[int, int] = field(default_factory=dict)        # track -> 0 / 1
    merge: dict[int, int] = field(default_factory=dict)       # absorbed track -> surviving (first) track

    @property
    def non_team(self) -> frozenset[int]:
        """Tracks that are not outfield players of a team (goalkeeper / referee)."""
        return self.goalkeeper | self.referee


def _from_dict(d: dict[str, Any]) -> Overrides:
    ids = lambda k: frozenset(int(i) for i in (d.get(k) or []))
    team = {int(k): TEAM_ID[str(v).upper()] for k, v in (d.get("team_overrides") or {}).items()}
    merge = {int(k): int(v) for k, v in (d.get("merge_map") or {}).items()}
    return Overrides(ids("goalkeeper_tracks"), ids("referee_tracks"), ids("ignore_tracks"), team, merge)


def load_config(config: str | Path) -> Overrides:
    """Lists from a panorama config file (missing keys = empty)."""
    import yaml

    return _from_dict((yaml.safe_load(Path(config).read_text()) or {}).get("panorama", {}))


def _merge_map(run_dir: str | Path, cfg: dict[str, Any]) -> dict[int, int]:
    """{absorbed: surviving} from merge_tracks; stops on overlapping frames unless the pair is in allow_overlap."""
    from futbol.io.sink import read_run_table

    pairs = [tuple(int(i) for i in p) for p in (cfg.get("merge_tracks") or [])]
    if not pairs:
        return {}
    allowed = {frozenset(int(i) for i in p) for p in (cfg.get("allow_overlap") or [])}
    trk = read_run_table(run_dir, "tracks", raw=True)
    frames: dict[int, set[int]] = {}
    for f, i in zip(trk["frame"], trk["track_id"]):
        frames.setdefault(int(i), set()).add(int(f))
    out: dict[int, int] = {}
    for a, b in pairs:
        if not frames.get(a) or not frames.get(b):
            raise SystemExit(f"merge_tracks {[a, b]}: track {a if not frames.get(a) else b} is not in the run")
        first, second = (a, b) if min(frames[a]) <= min(frames[b]) else (b, a)
        both = sorted(frames[a] & frames[b])
        if both and frozenset((a, b)) not in allowed:
            raise SystemExit(f"merge_tracks {[a, b]}: the tracks overlap in {len(both)} frames ({both[0]}-{both[-1]}); "
                             f"list the pair in allow_overlap to keep the first track's rows there, or do not merge")
        out[second] = first
    return out


def sync(run_dir: str | Path, config: str | Path | None) -> Overrides:
    """Write the config's lists to <run>/overrides.json and return them (no config file: keep what is there)."""
    if config is None or not Path(config).exists():
        return for_run(run_dir)
    cfg = (yaml_load(config) or {}).get("panorama", {})
    cfg = {**cfg, "merge_map": _merge_map(run_dir, cfg)}
    data = {k: sorted(int(i) for i in (cfg.get(k) or [])) for k in KEYS}
    data["team_overrides"] = {str(k): str(v) for k, v in (cfg.get("team_overrides") or {}).items()}
    data["merge_map"] = {str(k): v for k, v in cfg["merge_map"].items()}
    (Path(run_dir) / FILE).write_text(json.dumps(data))
    return _from_dict(data)


def yaml_load(path: str | Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(Path(path).read_text()) or {}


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


TRACK_COLUMNS = ("track_id", "owner")        # columns holding track numbers (owner: -1 = nobody)


def transform(run_dir: str | Path, table: str, d: dict[str, list]) -> dict[str, list]:
    """Apply merge_tracks and team_overrides to a table read from the run (called by read_run_table)."""
    ov = for_run(run_dir)
    if not d or not (ov.merge or ov.team):
        return d
    d = dict(d)
    n = len(next(iter(d.values())))
    if ov.merge:
        keep = [True] * n
        if "track_id" in d and "frame" in d:        # overlapping frames: the surviving (first) track's row wins
            have = {(int(f), int(i)) for f, i in zip(d["frame"], d["track_id"]) if int(i) not in ov.merge}
            keep = [not (int(i) in ov.merge and (int(f), ov.merge[int(i)]) in have) for f, i in zip(d["frame"], d["track_id"])]
        elif "track_id" in d and table == "teams":   # one row per track: the surviving track's row stays
            keep = [int(i) not in ov.merge for i in d["track_id"]]
        for col in TRACK_COLUMNS:
            if col in d:
                d[col] = [ov.merge.get(int(v), int(v)) if int(v) >= 0 else v for v in d[col]]
        if not all(keep):
            d = {k: [x for x, kp in zip(v, keep) if kp] for k, v in d.items()}
    if ov.team and table in ("teams", "team_frames") and "team" in d and "track_id" in d:
        d["team"] = [ov.team.get(int(i), t) for i, t in zip(d["track_id"], d["team"])]
    return d
