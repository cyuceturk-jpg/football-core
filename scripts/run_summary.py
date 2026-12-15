"""Summary measures of bench runs. Usage: python scripts/run_summary.py runs/<run> [...]

ID duration = time between the first and last frame a tracking ID was seen (s). Ball ratio = fraction of frames with
at least one "ball" detection (including false positives, not compared with the true answer).
If the run has a `frame_quality` table (frame filter on), the person and ball measures are computed
from valid frames only; dropped frames do not enter the statistics.
"""
import glob
import json
import sys

import numpy as np
import pyarrow.parquet as pq


def load(d, k):
    files = sorted(glob.glob(f"{d}/{k}/*.parquet"))
    return pq.read_table(files).to_pydict() if files else None


for d in sys.argv[1:]:
    r = json.load(open(f"{d}/report.json"))
    n = r["frames"]
    fps = r["source"]["fps"]
    det, trk, q = load(d, "detections"), load(d, "tracks"), load(d, "frame_quality")
    ok = np.ones(n, bool)
    if q:
        for f, o in zip(q["frame"], q["ok"]):
            ok[f] = o
    seen, pc, ball = set(), np.zeros(n, int), set()
    for f, c, x, y in zip(det["frame"], det["cls"], det["x1"], det["y1"]):
        if (f, c, x, y) in seen:  # duplicates that can come from overlapping windows
            continue
        seen.add((f, c, x, y))
        if c == "person":
            pc[f] += 1
        elif c == "ball":
            ball.add(f)
    pc_ok = pc[ok]
    # Zones: the position of the foot point in the frame height; pitch 25-85%, bottom edge > 85%.
    H = r["source"]["height"]
    zone_n = {"pitch": 0, "lower": 0, "stands": 0}
    pitch_ids = set()
    for f, tid, fy in zip(trk["frame"], trk["track_id"], trk["foot_y"]):
        z = "stands" if fy / H < 0.25 else "pitch" if fy / H <= 0.85 else "lower"
        zone_n[z] += 1
        if z == "pitch":
            pitch_ids.add(tid)
    span = {}
    for f, tid in zip(trk["frame"], trk["track_id"]):
        a, b = span.get(tid, (f, f))
        span[tid] = (min(a, f), max(b, f))
    dur = np.array([(b - a + 1) / fps for a, b in span.values()])
    ff = r.get("frame_filter", {})
    print(json.dumps(dict(
        run=d.rstrip("/").split("/")[-1], size=r["config"]["detector"]["size"],
        valid_frames=int(ok.sum()), dropped_s=ff.get("dropped_s", 0.0),
        persons_mean=round(float(pc_ok.mean()), 1), persons_median=float(np.median(pc_ok)),
        persons_min=int(pc_ok.min()), persons_max=int(pc_ok.max()),
        ball_ratio=round(100 * len([f for f in ball if ok[f]]) / int(ok.sum()), 1),
        id_count=len(span), id_median_s=round(float(np.median(dur)), 1),
        id_over_10s=int((dur > 10).sum()), id_under_1s=int((dur < 1).sum()),
        tracker_resets=r.get("tracker_resets", 0),
        tracks_pitch_per_frame=round(zone_n["pitch"] / n, 1), tracks_lower_per_frame=round(zone_n["lower"] / n, 2),
        tracks_stands_per_frame=round(zone_n["stands"] / n, 2), pitch_ids=len(pitch_ids),
        off_pitch=r.get("pitch", {}).get("off_pitch"),
        fps=r["fps"], rt=r["realtime_factor"], detect_ms=round(1000 * r["stage_s"]["detect"] / n, 1),
        filter_ms=round(1000 * r["stage_s"].get("frame_filter", 0) / n, 2),
        track_ms=round(1000 * r["stage_s"]["track"] / n, 1), rss=r["peak_rss_mb"],
    ), ensure_ascii=False))
