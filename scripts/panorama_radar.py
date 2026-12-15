"""Pitch-metre radar table for the panorama run, then distance / speed / heat-map tables (futbol.stats).
Usage: python scripts/panorama_radar.py runs/panorama [--points configs/homography/panorama.yaml] [--config configs/panorama.yaml]
The pitch model comes from the `model:` key of the points file: `cylindrical` or `single` (default single)."""
import argparse, json
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, yaml

import sys
sys.path.insert(0, str(Path(__file__).parent))
from panorama_homography import errs, image_size, loo, make_model
from futbol.io.sink import read_run_table
from futbol.stats import compute_stats

ap = argparse.ArgumentParser(); ap.add_argument("run", type=Path)
ap.add_argument("--points", default="configs/homography/panorama.yaml"); ap.add_argument("--config", default="configs/panorama.yaml")
a = ap.parse_args(); run = a.run
from futbol.overrides import sync; sync(run, a.config)      # goalkeeper_tracks / referee_tracks / ignore_tracks -> run/overrides.json
cfg = yaml.safe_load(open(a.points)); crop = yaml.safe_load(open(a.config))["panorama"]["crop"]
ip = np.array([p["image"] for p in cfg["points"]], float); pp = np.array([p["pitch"] for p in cfg["points"]], float)
model = make_model(cfg).fit(ip, pp)
loo_median = float(np.median(loo(type(model), ip, pp, image_size(cfg))))   # leave-one-out error in metres
trk = read_run_table(run, "tracks")
feet = np.c_[np.array(trk["foot_x"]) + crop[0], np.array(trk["foot_y"]) + crop[1]]    # crop -> panorama pixels
xy = model.to_pitch(feet)
rows = [{"t": t, "frame": f, "track_id": i, "px": float(x), "py": float(y)} for t, f, i, (x, y) in zip(trk["t"], trk["frame"], trk["track_id"], xy)]
d = run / "radar"; d.mkdir(exist_ok=True); pq.write_table(pa.Table.from_pylist(rows), d / "part-00000.parquet")
inside = float(((xy[:, 0] >= -3) & (xy[:, 0] <= 108) & (xy[:, 1] >= -3) & (xy[:, 1] <= 71)).mean())
(run / "radar_summary.json").write_text(json.dumps(dict(model=cfg.get("model", "single"), points=len(ip), fit_median_m=round(float(np.median(errs(model, ip, pp))), 2),
    params=[round(float(v), 3) for v in getattr(model, "v", [])[8:]], radar_rows=len(rows), inside_pitch_ratio=round(inside, 4),
    note=f"pitch size taken from the points file ({cfg.get('pitch_length')} x {cfg.get('pitch_width')} m, not measured on site); "
         f"leave-one-out median {loo_median:.2f} m on {len(ip)} points (scripts/panorama_homography.py)"), indent=1))
print(json.dumps(compute_stats(run), ensure_ascii=False, indent=1)); print("inside pitch ratio", round(inside, 4))
