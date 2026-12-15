"""Benchmark tool.

Runs a clip through the streaming pipeline and measures:
  - decoding speed (frames/s) and the ratio to real time
  - time per stage
  - peak memory (RSS) and ring buffer size
  - number of rows written

The result is written to `runs/<clip>-<time>/report.json`; reports are built from these
files. With `--no-models` there is no model: what is measured is the base cost of the pipeline.

Usage:
    futbol-bench data/clips/sample.mp4
    futbol-bench data/clips/sample.mp4 --work-width 1920 --no-hwaccel --max-seconds 60
    futbol-bench --synthetic 60      # with no clip, generate and measure a 60 s synthetic video
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from futbol.config import Config
from futbol.device import select_device
from futbol.io.sink import ParquetSink
from futbol.io.source import VideoFileSource
from futbol.pipeline import Pipeline


def build_stages(cfg: Config, info, run_dir: Path, preview: bool = False) -> list:
    """Build the frame stages from the configuration. Without a model, only the frame index."""
    from futbol.pipeline import FrameIndexStage

    stages: list = [FrameIndexStage()]
    scale = (info.width / info.work_width, info.height / info.work_height)
    if cfg.detector.enabled:
        from futbol.detect import DetectionStage, RFDETRDetector

        d = cfg.detector
        weak = cfg.ball.enabled and cfg.ball.hysteresis
        detector = RFDETRDetector(size=d.size, compile=d.compile, dtype=d.dtype,
                                  models_dir=d.models_dir, person_threshold=d.person_threshold,
                                  ball_threshold=min(d.ball_threshold, cfg.ball.weak_threshold) if weak
                                  else d.ball_threshold, weights=d.weights)
        if d.tile_rows:
            from futbol.detect import TiledDetector

            detector = TiledDetector(detector, rows=tuple(d.tile_rows), cols=d.tile_cols,
                                     overlap=d.tile_overlap, every_n=d.tile_every_n,
                                     auto_band=d.tile_auto_band)
        stages.append(DetectionStage(detector, scale=scale, every_n=d.every_n,
                                           ball_strong=d.ball_threshold if weak else None))
        if cfg.frame_filter.enabled:
            from futbol.frame_filter import FrameFilterStage

            f = cfg.frame_filter
            stages.append(FrameFilterStage(info.fps, info.height, green_min=f.green_min,
                                           height_max=f.height_max, person_min=f.person_min,
                                           min_passed=f.min_passed))
        if cfg.pitch.enabled:
            from futbol.pitch import PitchStage

            stages.append(PitchStage(scale, line_margin=cfg.pitch.line_margin,
                                     use_touchline=cfg.pitch.touchline))
        if cfg.ball.enabled:
            from futbol.camera import CameraMotionStage

            stages.append(CameraMotionStage(scale))
        if cfg.tracker.enabled:
            from futbol.track import TrackStage

            stages.append(TrackStage(info.fps, kind=cfg.tracker.kind, scale=scale,
                                     lost_seconds=cfg.tracker.lost_seconds,
                                     high_conf=cfg.tracker.high_conf,
                                     activation=cfg.tracker.activation))
            if cfg.team.enabled:
                from futbol.team import TeamFeatureStage

                stages.append(TeamFeatureStage(scale))
    # The preview is no longer a frame stage: when the run ends render.py draws it from the tables (the ball stage and
    # team assignment are window stages, so they would not be visible in frame-by-frame drawing).
    return stages


def run_bench(video: Path, cfg: Config, max_seconds: float | None = None,
              start_s: float | None = None, preview: bool = False) -> dict:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.output.dir) / f"{video.stem}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with VideoFileSource(video, work_width=cfg.source.work_width, hwaccel=cfg.source.hwaccel,
                         start_s=start_s, max_seconds=max_seconds) as src:
        t_load = time.perf_counter()
        stages = build_stages(cfg, src.info, run_dir, preview)
        load_s = time.perf_counter() - t_load
        window_stages = []
        if cfg.detector.enabled and cfg.tracker.enabled and cfg.team.enabled:
            from futbol.team import TeamStage

            tm = cfg.team
            window_stages.append(TeamStage(k=tm.k, merge_dist=tm.merge_dist, other_dist=tm.other_dist,
                                           use_other_clusters=tm.other_clusters))
        if cfg.detector.enabled and cfg.tracker.enabled and cfg.ball.enabled:
            from futbol.ball import BallPossessionStage

            b = cfg.ball
            window_stages.append(BallPossessionStage(
                b.max_gap_s, b.near_ratio, window_overlap_s=cfg.window.length_s - cfg.window.step_s,
                static_px=b.static_px, frame_height=src.info.height, fps=src.info.fps,
                flag_static=b.flag_static, hysteresis=b.hysteresis, hyst_s=b.hyst_s,
                hyst_px=b.hyst_px, hyst_speed_px=b.hyst_speed_px, hyst_max_run=b.hyst_max_run,
                unflag_near=b.unflag_near))
        pipe = Pipeline(
            src, ParquetSink(run_dir), frame_stages=stages, window_stages=window_stages,
            window_length_s=cfg.window.length_s, window_step_s=cfg.window.step_s,
            ring_seconds=cfg.ring_buffer.seconds, ring_budget_mb=cfg.ring_buffer.memory_budget_mb,
        )
        stats = pipe.run()
        info = src.info

    report_clip = {"start_s": start_s, "max_seconds": max_seconds}
    report = {
        "video": str(video),
        "clip": report_clip,
        "source": asdict(info),
        "config": asdict(cfg),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "torch_device": select_device()},
        "model_load_s": round(load_s, 2),
        "frames": stats.frames,
        "windows": stats.windows,
        "video_s": round(stats.video_s, 2),
        "wall_s": round(stats.wall_s, 2),
        "fps": round(stats.fps, 1),
        "realtime_factor": round(stats.realtime_factor, 2),
        "stage_s": {k: round(v, 3) for k, v in stats.stage_s.items()},
        "peak_rss_mb": round(stats.peak_rss_mb, 1),
        "ring_capacity_frames": stats.ring_capacity,
        "ring_peak_mb": round(stats.ring_peak_mb, 1),
        "rows_written": pipe.sink.rows_written,
        "run_dir": str(run_dir),
    }
    for st in stages:
        if st.name == "frame_filter":
            report["frame_filter"] = st.summary()
        elif st.name == "pitch":
            report["pitch"] = st.summary()
        elif st.name == "track":
            report["tracker_resets"] = st.resets
    for st in window_stages:
        if st.name == "team":
            report["team"] = st.summary()
        if st.name == "ball":
            report["ball"] = st.summary(stats.frames)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if preview:
        from futbol.render import render_run

        t0 = time.perf_counter()
        render_run(run_dir, video)
        report["preview_s"] = round(time.perf_counter() - t0, 2)  # not included in the speed measurement
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Streaming pipeline benchmark")
    p.add_argument("video", nargs="?", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--work-width", type=int)
    p.add_argument("--no-hwaccel", action="store_true")
    p.add_argument("--start", type=float, help="start second")
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--no-models", action="store_true", help="measure video decoding only")
    p.add_argument("--weights", type=Path, help="fine-tuned RF-DETR weights (.pth); the size must match --detector-size")
    p.add_argument("--detector-size", choices=["nano", "small", "medium", "large"])
    p.add_argument("--tracker", choices=["botsort", "bytetrack"])
    p.add_argument("--every-n", type=int, help="detect once every n frames")
    p.add_argument("--no-frame-filter", action="store_true", help="turn off the frame filter")
    p.add_argument("--person-threshold", type=float, help="person detection threshold (default 0.3)")
    p.add_argument("--tiles", type=float, metavar="ALT",
                   help="split the band from the top of the frame down to the fraction ALT into 3 tiles and detect on them separately")
    p.add_argument("--tile-cols", type=int, help="number of tiles (default 3)")
    p.add_argument("--tile-every", type=int, help="run the tiles every n frames (speed)")
    p.add_argument("--tile-auto", action="store_true",
                   help="start the band at the upper edge of the grass (--tiles becomes the band height)")
    p.add_argument("--tracker-high-conf", type=float,
                   help="the tracker's high-confidence and new-track threshold (default 0.5)")
    p.add_argument("--no-pitch", action="store_true", help="turn off off-pitch filtering (before/after measurement)")
    p.add_argument("--no-team", action="store_true", help="turn off team separation")
    p.add_argument("--ball-hysteresis", action="store_true",
                   help="accept a weak ball candidate if it is near a trusted ball")
    p.add_argument("--no-ball-fill", action="store_true", help="turn off the ball selection/filling stage")
    p.add_argument("--no-static-flag", action="store_true",
                   help="turn off the static ball candidate (penalty spot) rule (for before/after measurement)")
    p.add_argument("--preview", action="store_true", help="write a preview video with boxes")
    p.add_argument("--synthetic", type=float, metavar="SN",
                   help="generate a synthetic 1080p/50fps video of this length instead of a clip")
    a = p.parse_args(argv)

    cfg = Config.load(a.config if a.config.exists() else None)
    if a.work_width:
        cfg.source.work_width = a.work_width
    if a.no_hwaccel:
        cfg.source.hwaccel = False
    if a.no_models:
        cfg.detector.enabled = False
    if a.weights:
        cfg.detector.weights = str(a.weights)
    if a.detector_size:
        cfg.detector.size = a.detector_size
    if a.tracker:
        cfg.tracker.kind = a.tracker
    if a.every_n:
        cfg.detector.every_n = a.every_n
    if a.no_frame_filter:
        cfg.frame_filter.enabled = False
    if a.person_threshold is not None:
        cfg.detector.person_threshold = a.person_threshold
    if a.tiles:
        cfg.detector.tile_rows = [0.0, a.tiles]
    if a.tile_cols:
        cfg.detector.tile_cols = a.tile_cols
    if a.tile_every:
        cfg.detector.tile_every_n = a.tile_every
    if a.tile_auto:
        cfg.detector.tile_auto_band = True
    if a.tracker_high_conf is not None:
        cfg.tracker.high_conf = cfg.tracker.activation = a.tracker_high_conf
    if a.no_pitch:
        cfg.pitch.enabled = False
    if a.no_team:
        cfg.team.enabled = False
    if a.ball_hysteresis:
        cfg.ball.hysteresis = True
    if a.no_ball_fill:
        cfg.ball.enabled = False
    if a.no_static_flag:
        cfg.ball.flag_static = False

    video = a.video
    if a.synthetic:
        from futbol.synthetic import make_video
        video = make_video(Path("data/synthetic") / f"synthetic_{int(a.synthetic)}s.mp4",
                           seconds=a.synthetic, fps=50, width=1920, height=1080)
    if video is None:
        p.error("a video path or --synthetic is required")

    r = run_bench(video, cfg, max_seconds=a.max_seconds, start_s=a.start, preview=a.preview)
    s = r["source"]
    print(f"\nClip: {r['video']}")
    print(f"  {s['width']}x{s['height']} @ {s['fps']:.2f} fps, codec={s['codec']}, "
          f"hardware decoding={s['hwaccel'] or 'none'}, working resolution={s['work_width']}x{s['work_height']}")
    print(f"  model load/compile: {r['model_load_s']} s")
    print(f"  {r['frames']} frames, {r['video_s']} s of video, {r['wall_s']} s processing")
    print(f"  speed: {r['fps']} frames/s  ({r['realtime_factor']}x real time)")
    print(f"  stages (s): {r['stage_s']}")
    print(f"  peak memory: {r['peak_rss_mb']} MB, ring buffer: {r['ring_capacity_frames']} frames / "
          f"{r['ring_peak_mb']} MB")
    print(f"  windows: {r['windows']}, rows written: {r['rows_written']}")
    ff = r.get("frame_filter")
    if ff:
        print(f"  frame filter: {ff['dropped_frames']} frames / {ff['dropped_s']} s dropped "
              f"({100 * ff['dropped_ratio']:.1f}%), failed checks: {ff['fail_counts']}, "
              f"tracker resets: {r.get('tracker_resets', 0)}")
        if ff["dropped_ranges_s"]:
            print(f"  dropped ranges (s): {ff['dropped_ranges_s']}")
    pt = r.get("pitch")
    if pt:
        print(f"  off pitch: {pt['off_pitch']} person detections ({100 * pt['off_ratio']:.1f}%; "
              f"reason {pt['off_by_reason']}), frames with a touchline found {100 * pt['touchline_found_ratio']:.0f}%")
    tm = r.get("team")
    if tm:
        print(f"  teams: tracks {tm['tracks_by_team']}, A<->B changes inside a track (suspected ID switch) {tm['switch_suspects']}, team<->other {tm['switch_team_other']}, clusters (Lab centre, tracks): "
              f"{[(c['center_Lab'], c['tracks']) for c in tm['clusters']]}")
    b = r.get("ball")
    if b:
        print(f"  ball: detected {100 * b['ball_ratio_detected']:.1f}% (trusted "
              f"{100 * b['ball_ratio_trusted']:.1f}%, suspicious {b['suspicious_frames']} frames, "
              f"moving preferred {b['preferred_moving_frames']} frames), with filling "
              f"{100 * b['ball_ratio_with_fill']:.1f}% ({b['filled_frames']} frames, "
              f"{b['gaps_filled']} gaps)")
    print(f"  report: {r['run_dir']}/report.json")
    if a.preview:
        print(f"  preview: {r['run_dir']}/preview.mp4")


if __name__ == "__main__":
    main()
