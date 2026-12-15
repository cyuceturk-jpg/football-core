"""Re-run off-pitch filtering on the detections of a saved run (no model).

Zones by the position of the foot point in the frame height (rough):
stands < 25%, pitch 25-85%, bottom edge/dugout > 85%.
Usage:
    python scripts/pitch_replay.py runs/<run> [--line-margin 0.6] [--no-line] [--dump frames.json]
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from futbol.io.source import VideoFileSource
from futbol.pitch import classify, field_mask, find_touchline

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--line-margin", type=float, default=0.6)
p.add_argument("--no-line", action="store_true")
p.add_argument("--every", type=int, default=1, help="every n frames")
p.add_argument("--dump", help="write the per-frame results to JSON")
a = p.parse_args()

r = json.load(open(f"{a.run}/report.json"))
d = pq.read_table(sorted(glob.glob(f"{a.run}/detections/*.parquet"))).to_pydict()
by = defaultdict(list)
for f, c, x1, y1, x2, y2 in zip(d["frame"], d["cls"], d["x1"], d["y1"], d["x2"], d["y2"]):
    if c == "person":
        by[f].append((x1, y1, x2, y2))
H = r["source"]["height"]
cnt = defaultdict(lambda: [0, 0])  # zone -> [total, off pitch]
why_c = defaultdict(int)
line_found = n = 0
dump = {}
with VideoFileSource(r["video"], work_width=r["config"]["source"]["work_width"], hwaccel=False) as src:
    sx = src.info.width / src.info.work_width
    for fr in src:
        if fr.index % a.every:
            continue
        boxes = np.array(by.get(fr.index, []), np.float32).reshape(-1, 4)
        mask, v, k = field_mask(fr.image)
        line = None if a.no_line else find_touchline(mask, v)
        on, why = classify(boxes, mask, k * sx, line, a.line_margin)
        n += 1
        line_found += line is not None
        for b, o, w in zip(boxes, on, why):
            fy = b[3] / H
            zone = "stands" if fy < 0.25 else "pitch" if fy <= 0.85 else "lower"
            cnt[zone][0] += 1
            cnt[zone][1] += not o
            why_c[w] += 1
        if a.dump:
            dump[fr.index] = {"line": [line[0], line[1] * k * sx] if line else None,
                              "boxes": boxes.tolist(), "on": on.tolist(), "why": why}
print(json.dumps({"frames": n, "frames_with_line": round(line_found / n, 3),
                  "zone": {z: {"persons_per_frame": round(t / n, 2), "off_pitch_per_frame": round(o / n, 2)}
                           for z, (t, o) in cnt.items()},
                  "reason": dict(why_c)}, ensure_ascii=False))
if a.dump:
    json.dump(dump, open(a.dump, "w"))
