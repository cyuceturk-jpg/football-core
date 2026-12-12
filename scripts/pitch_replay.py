"""Saha dışı elemeyi kayıtlı bir koşunun tespitleri üzerinde yeniden çalıştırır (modelsiz).

Bölgeler ayak noktasının kare yüksekliğindeki yerine göre (docs/09 ile aynı, kaba):
tribün < %25, saha %25-85, alt kenar/kulübe > %85.
Kullanım:
    python scripts/pitch_replay.py runs/<koşu> [--line-margin 0.6] [--no-line] [--dump kareler.json]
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
p.add_argument("--every", type=int, default=1, help="her n karede bir")
p.add_argument("--dump", help="kare başına sonuçları JSON'a yaz")
a = p.parse_args()

r = json.load(open(f"{a.run}/report.json"))
d = pq.read_table(sorted(glob.glob(f"{a.run}/detections/*.parquet"))).to_pydict()
by = defaultdict(list)
for f, c, x1, y1, x2, y2 in zip(d["frame"], d["cls"], d["x1"], d["y1"], d["x2"], d["y2"]):
    if c == "person":
        by[f].append((x1, y1, x2, y2))
H = r["source"]["height"]
cnt = defaultdict(lambda: [0, 0])  # bölge -> [toplam, saha dışı]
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
            zone = "tribun" if fy < 0.25 else "saha" if fy <= 0.85 else "alt"
            cnt[zone][0] += 1
            cnt[zone][1] += not o
            why_c[w] += 1
        if a.dump:
            dump[fr.index] = {"line": [line[0], line[1] * k * sx] if line else None,
                              "boxes": boxes.tolist(), "on": on.tolist(), "why": why}
print(json.dumps({"kare": n, "cizgi_bulunan_kare": round(line_found / n, 3),
                  "bolge": {z: {"kisi_kare": round(t / n, 2), "saha_disi_kare": round(o / n, 2)}
                            for z, (t, o) in cnt.items()},
                  "sebep": dict(why_c)}, ensure_ascii=False))
if a.dump:
    json.dump(dump, open(a.dump, "w"))
