"""Re-run the tracking stage on the detections of a saved run (no model).

For measuring the tracker thresholds before/after. Usage:
    python scripts/track_replay.py runs/<run> [--high-conf 0.3] [--activation 0.3] [--dump tracks.json]
Output: number of tracks, mean tracks per frame, number of short (< 1 s) tracks, and the fraction of
on-pitch person detections covered by at least one track.
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from futbol.detect import Detections
from futbol.io.source import VideoFileSource
from futbol.pipeline import Context
from futbol.track import TrackStage

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--high-conf", type=float, default=0.5)
p.add_argument("--activation", type=float, default=0.5)
p.add_argument("--dump", help="write the track rows to this JSON file")
a = p.parse_args()


def read(name):
    files = sorted(glob.glob(f"{a.run}/{name}/*.parquet"))
    d = pq.read_table(files).to_pydict()
    return [dict(zip(d, v)) for v in zip(*d.values())]


r = json.load(open(f"{a.run}/report.json"))
fps = r["source"]["fps"]
persons, on = defaultdict(list), {}
for row in read("detections"):
    if row["cls"] == "person":
        persons[row["frame"]].append(row)
for row in read("pitch"):
    on[(row["frame"], round(row["x1"], 1), round(row["y1"], 1))] = row["on_pitch"]
bad = {row["frame"] for row in read("frame_quality") if not row["ok"]}

rows, n_det, n_frames = [], 0, 0
with VideoFileSource(r["video"], work_width=r["config"]["source"]["work_width"], hwaccel=False) as src:
    scale = (src.info.width / src.info.work_width, src.info.height / src.info.work_height)
    st = TrackStage(fps, scale=scale, high_conf=a.high_conf, activation=a.activation)
    ctx = Context(ring=None)
    for fr in src:
        ps = persons.get(fr.index, [])
        det = Detections(np.array([[q["x1"], q["y1"], q["x2"], q["y2"]] for q in ps], np.float32).reshape(-1, 4),
                         np.array([q["conf"] for q in ps], np.float32),
                         np.array(["person"] * len(ps), dtype="<U6"))
        keep = np.array([on.get((fr.index, round(q["x1"], 1), round(q["y1"], 1)), True) for q in ps], bool)
        ctx.state.update(detections=det, on_pitch=keep, frame_ok=fr.index not in bad)
        rows += st.process(fr, ctx).get("tracks", [])
        n_det += int(keep.sum())
        n_frames += 1
length = defaultdict(int)
for row in rows:
    length[row["track_id"]] += 1
print(json.dumps({"high_conf": a.high_conf, "activation": a.activation, "tracks": len(length),
                  "short_tracks_under_1s": sum(n < fps for n in length.values()),
                  "tracks_per_frame": round(len(rows) / n_frames, 2),
                  "covered_detections": round(len(rows) / max(1, n_det), 3)}, ensure_ascii=False))
if a.dump:
    json.dump(rows, open(a.dump, "w"))
