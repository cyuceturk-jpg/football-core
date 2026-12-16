"""Frame-to-frame jitter of the radar positions, raw vs smoothed (the smoothing is drawing-only).

Usage: python scripts/radar_jitter.py RUN_DIR [--config configs/panorama.yaml] [--start S --seconds N] [--jump 1.5]
For every pair of consecutive frames of the same track (tracks left out of the statistics are skipped) it
measures the displacement in metres: mean, p95, and the number of "jumps" above --jump metres per frame.
"Roughness" is the mean |second difference| (m): a straight, steady run is ~0, noise is large.
The smoothing settings are the `viz:` block of the config."""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futbol.config import Config
from futbol.io.sink import read_run_table
from futbol.overrides import sync
from futbol.radar import excluded_track_ids
from futbol.smoothing import smooth_tracks


def measure(rows: dict[int, list], keep: set[tuple[int, int]], jump: float) -> dict:
    """rows: {frame: [(id, x, y)]}; only the (frame, id) pairs in `keep` (the raw ones) are compared."""
    seq: dict[int, dict[int, tuple[float, float]]] = {}
    for f, lst in rows.items():
        for i, x, y in lst:
            if (f, i) in keep:
                seq.setdefault(i, {})[f] = (x, y)
    step, rough = [], []
    for pts in seq.values():
        fs = sorted(pts)
        xy = np.array([pts[f] for f in fs]); fr = np.array(fs)
        ok = np.diff(fr) == 1
        d = np.hypot(*np.diff(xy, axis=0).T)
        step += list(d[ok])
        dd = np.hypot(*np.diff(xy, 2, axis=0).T)
        rough += list(dd[(np.diff(fr)[:-1] == 1) & (np.diff(fr)[1:] == 1)])
    step = np.array(step)
    return {"pairs": len(step), "mean_m": float(step.mean()), "p95_m": float(np.percentile(step, 95)),
            "jumps": int((step > jump).sum()), "roughness_m": float(np.mean(rough))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path); ap.add_argument("--config", default="configs/panorama.yaml")
    ap.add_argument("--start", type=float); ap.add_argument("--seconds", type=float)
    ap.add_argument("--jump", type=float, default=1.5, help="metres per frame counted as a jump")
    a = ap.parse_args()
    sync(a.run, a.config)
    viz = Config.load(a.config).viz
    r = read_run_table(a.run, "radar")
    fps = max(r["frame"]) / max(r["t"])
    skip = excluded_track_ids(a.run)
    sel = [k for k, (i, t) in enumerate(zip(r["track_id"], r["t"]))
           if int(i) not in skip and (a.start is None or a.start <= t < a.start + a.seconds)]
    fr, ids, x, y = ([r[c][k] for k in sel] for c in ("frame", "track_id", "px", "py"))
    keep = {(int(f), int(i)) for f, i in zip(fr, ids)}
    raw = smooth_tracks(fr, ids, x, y, fps, window_s=0.0, fill_gap=0)
    sm = smooth_tracks(fr, ids, x, y, fps, window_s=viz.smooth_s, fill_gap=viz.fill_gap_frames)
    b, s = measure(raw, keep, a.jump), measure(sm, keep, a.jump)
    scope = "whole run" if a.start is None else f"{a.start:g}-{a.start + a.seconds:g} s"
    print(f"{scope}, {fps:g} fps, smoothing window {viz.smooth_s:g} s, jump > {a.jump:g} m/frame")
    print(f"{'':12}{'mean m':>9}{'p95 m':>9}{'jumps':>8}{'rough m':>9}{'pairs':>8}")
    for name, m in (("raw", b), ("smoothed", s)):
        print(f"{name:12}{m['mean_m']:9.3f}{m['p95_m']:9.3f}{m['jumps']:8d}{m['roughness_m']:9.3f}{m['pairs']:8d}")


if __name__ == "__main__":
    main()
