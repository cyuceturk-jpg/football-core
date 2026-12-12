"""Takım aşamasını kayıtlı bir koşunun `appearance` tablosu üzerinde yeniden çalıştırır (modelsiz).

Kullanım:
    python scripts/team_replay.py runs/<koşu> [--l-weight 0.3] [--other-dist 22] [--merge-dist 20]
Not: tek pencere varsayar (klip <= 30 sn).
"""
import argparse
import glob
import json
import math

import numpy as np
import pyarrow.parquet as pq

import futbol.team as team
from futbol.pipeline import Context, TableWindow
from futbol.stream.window import Window

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--l-weight", type=float)
p.add_argument("--other-dist", type=float, default=22.0)
p.add_argument("--merge-dist", type=float, default=20.0)
p.add_argument("--no-other-clusters", action="store_true", help="eski atama: yalnız takım merkezi + eşik")
a = p.parse_args()
if a.l_weight is not None:
    team._W = np.array([a.l_weight, 1.0, 1.0])
d = pq.read_table(sorted(glob.glob(f"{a.run}/appearance/*.parquet"))).to_pydict()
rows = [dict(zip(d, v)) for v in zip(*d.values())]
w = Window(index=0, start=-math.inf, end=math.inf, commit_start=-math.inf, commit_end=math.inf)
st = team.TeamStage(merge_dist=a.merge_dist, other_dist=a.other_dist,
                    use_other_clusters=not a.no_other_clusters)
out = st.process(TableWindow(window=w, tables={"appearance": rows}), Context(ring=None))
sw = out.get("team_switches", [])
ab = [s for s in sw if {s["from_team"], s["to_team"]} == {0, 1}]
s = st.summary()
print(json.dumps({"L_agirlik": float(team._W[0]), "iz": s["tracks_by_team"], "degisim_toplam": len(sw),
                  "degisim_A_B": [(round(x["t"], 2), x["track_id"]) for x in ab],
                  "kumeler": [(c["center_Lab"], c["tracks"]) for c in s["clusters"]]}, ensure_ascii=False))
