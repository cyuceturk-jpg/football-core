"""Configuration: turns a configs/*.yaml file into typed objects."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class SourceConfig:
    hwaccel: bool = False
    work_width: int | None = 1280


@dataclass
class RingBufferConfig:
    seconds: float = 3.0
    memory_budget_mb: float = 1500.0


@dataclass
class WindowConfig:
    length_s: float = 30.0
    step_s: float = 25.0

    def __post_init__(self) -> None:
        if not 0 < self.step_s <= self.length_s:
            raise ValueError("Window step must be greater than 0 and at most the window length.")


@dataclass
class DetectorConfig:
    enabled: bool = True
    backend: str = "rfdetr"
    size: str = "small"           # nano | small | medium | large (Apache-2.0)
    compile: bool = True
    dtype: str = "float16"
    person_threshold: float = 0.3   # project decision of 2026-12-11
    ball_threshold: float = 0.25
    every_n: int = 1              # detect once every n frames
    models_dir: str = "models"
    weights: str | None = None    # fine-tuned weights (.pth); if empty, COCO weights (R&D only)
    # Tiling: a band of the image (e.g. the upper half, the far side) is split into pieces
    # and fed to the model separately, so small/distant players reach the model larger.
    tile_rows: list[float] | None = None   # [top, bottom] as a fraction of frame height, e.g. [0.0, 0.5]
    tile_cols: int = 3
    tile_overlap: float = 0.2     # overlap ratio of neighbouring tiles (for players cut at an edge)
    tile_every_n: int = 1         # tiles every n frames (full frame only in between); for speed
    tile_auto_band: bool = False  # band starts at the upper edge of the grass (height = tile_rows difference)


@dataclass
class FrameFilterConfig:
    """Drop frames that are not live play (see frame_filter.py)."""
    enabled: bool = True
    green_min: float = 0.45       # lower bound of the grass-green ratio
    height_max: float = 0.20      # upper bound of median person box height / frame height
    person_min: int = 8           # lower bound of the person count
    min_passed: int = 3           # number of checks that must pass (3 = all)


@dataclass
class PitchConfig:
    """Off-pitch filtering: green pitch mask + near touchline (pitch.py)."""
    enabled: bool = True
    line_margin: float = 0.6      # below the touchline by this much (x box height) is off-pitch; the assistant referee stays in
    touchline: bool = True        # False: green mask only


@dataclass
class TrackerConfig:
    enabled: bool = True
    kind: str = "botsort"         # botsort (camera-motion compensation) | bytetrack
    lost_seconds: float = 1.5
    high_conf: float = 0.35       # below this only keeps an existing track alive (ByteTrack 2nd association)
    activation: float = 0.35      # minimum confidence to start a new track (at 0.5 players on the far line
    #                               and goalkeepers got no track; measured)


@dataclass
class TeamConfig:
    """Team A / B / other by shirt colour (team.py)."""
    enabled: bool = True
    k: int = 4                    # initial cluster count; close clusters are merged
    merge_dist: float = 20.0      # clusters closer than this are the same team (Lab, L x 0.5)
    other_dist: float = 22.0      # a colour farther than this from the nearest team centre is "other"
    other_clusters: bool = True   # a colour closer to a non-team cluster (referee/keeper) is also "other"


@dataclass
class BallConfig:
    """Ball selection, owner and possession gap filling (ball.py)."""
    enabled: bool = True
    max_gap_s: float = 2.5        # longer gaps are not filled; must be smaller than the window overlap
    near_ratio: float = 1.0       # "near" if ball-foot distance <= near_ratio x player height
    flag_static: bool = True      # flag a candidate that never moved (penalty spot) as suspicious
    static_px: float = 12.0       # at 1080p; a candidate that moves this much over the horizon is "moving"
    unflag_near: float | None = 0.5  # a static candidate at a player's foot (<= this x height) is not suspicious; None: off
    hysteresis: bool = False      # accept a weak candidate if it is near a trusted ball (ball.py)
    weak_threshold: float = 0.08  # detector ball threshold for hysteresis (lower bound for weak candidates)
    hyst_s: float = 0.5
    hyst_px: float = 30.0         # at 1080p, base distance allowed from a trusted ball
    hyst_speed_px: float = 25.0   # distance added per frame of gap
    hyst_max_run: int = 10        # at most this many weak frames in a row


@dataclass
class VizConfig:
    """Drawing only (radar GIF): temporal smoothing of the radar positions. Statistics never use it."""
    smooth_s: float = 0.35        # smoothing window of player positions in seconds; 0 = raw positions
    fill_gap_frames: int = 5      # gaps up to this many frames are filled linearly when drawing
    ball_smooth_s: float = 0.0    # the ball is a fast, small object: 0 = not smoothed (keep it 0 or very small)


@dataclass
class TeamVoteConfig:
    """Temporal vote on the per-frame team label of a track (team_vote.py); used for drawing and team statistics."""
    window_s: float = 1.0         # sliding window ±window_s; 0 = off (the stored team_frames labels are used)
    switch_share: float = 0.7     # the label changes only if the opposite label holds more than this share of the window
    overlap_iou: float = 0.3      # a colour sample whose box overlaps another box by more than this IoU is ignored


@dataclass
class OutputConfig:
    dir: str = "runs"


@dataclass
class Config:
    source: SourceConfig = field(default_factory=SourceConfig)
    ring_buffer: RingBufferConfig = field(default_factory=RingBufferConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    frame_filter: FrameFilterConfig = field(default_factory=FrameFilterConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    team: TeamConfig = field(default_factory=TeamConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    team_vote: TeamVoteConfig = field(default_factory=TeamVoteConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        kwargs = {}
        for f in fields(cls):
            section_cls = f.default_factory  # type: ignore[misc]
            kwargs[f.name] = section_cls(**raw.get(f.name, {}))
        return cls(**kwargs)
