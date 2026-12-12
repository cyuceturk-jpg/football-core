"""Top aşamasını kayıtlı bir koşunun tabloları üzerinde yeniden çalıştırır (model yok, saniyeler sürer).

Parametre ayarı ve önce/sonra ölçümü için. Kullanım:
    python scripts/ball_replay.py runs/<koşu> [--static-px 12] [--drift 0.3] [--no-static-flag]
Not: tek pencere varsayar (klip <= pencere uzunluğu, 30 sn).
"""
import argparse
import glob
import json
import math

import pyarrow.parquet as pq

from futbol.ball import BallPossessionStage
from futbol.pipeline import Context, TableWindow
from futbol.stream.window import Window

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--static-px", type=float, default=12.0)
p.add_argument("--drift", type=float, default=0.3)
p.add_argument("--no-static-flag", action="store_true")
p.add_argument("--dump", help="ball satırlarını bu JSON dosyasına yaz")
a = p.parse_args()

r = json.load(open(f"{a.run}/report.json"))
tables = {}
for name in ("frames", "frame_quality", "camera", "detections", "tracks"):
    files = sorted(glob.glob(f"{a.run}/{name}/*.parquet"))
    if files:
        d = pq.read_table(files).to_pydict()
        tables[name] = [dict(zip(d, vals)) for vals in zip(*d.values())]
w = Window(index=0, start=-math.inf, end=math.inf, commit_start=-math.inf, commit_end=math.inf)
st = BallPossessionStage(static_px=a.static_px, drift_px_per_frame=a.drift,
                         frame_height=r["source"]["height"], fps=r["source"]["fps"],
                         flag_static=not a.no_static_flag)
out = st.process(TableWindow(window=w, tables=tables), Context(ring=None))["ball"]
print(json.dumps(st.summary(r["frames"]), ensure_ascii=False))
if a.dump:
    json.dump(out, open(a.dump, "w"))
