"""List every "other" track (team value 2) of a run and write a contact sheet of video crops to check them by eye.
Usage: python scripts/other_tracks.py RUN_DIR [--config configs/panorama.yaml] [--per-track 3] [--out RUN_DIR/other_check.jpg]
Columns: track id, detector role, mean pitch position (m), duration (s), share of radar frames inside a penalty area,
and the colour class the drawings use: referee (yellow, role referee), goalkeeper (grey, role goalkeeper or > 50 % of
the time in a penalty area) or unassigned (neutral ring). Each crop is labelled with the track id and the class."""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futbol.colors import KEEPER_HEX, NEUTRAL_HEX, REFEREE_HEX, hex_to_rgb
from futbol.io.sink import read_run_table
from futbol.radar import other_tracks

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--config", default="configs/panorama.yaml")
ap.add_argument("--per-track", type=int, default=3, help="crops per track (spread over the track's life)")
ap.add_argument("--video", type=Path, help="default: the video path in the run's report.json")
ap.add_argument("--out", type=Path)
a = ap.parse_args()

rows = other_tracks(a.run)
print(f"{'track':>5} {'role':<11} {'mean x,y (m)':>14} {'dur s':>6} {'goal area':>9}  class")
for r in rows:
    pos = f"{r['mean_px']:.1f}, {r['mean_py']:.1f}" if r["mean_px"] is not None else "-"
    print(f"{r['track_id']:>5} {r['role']:<11} {pos:>14} {r['duration_s']:>6.1f} {100 * r['goal_area_share']:>8.0f}%  {r['kind']}")

rep = json.loads((a.run / "report.json").read_text())
x0, y0, x1, y1 = yaml.safe_load(open(a.config))["panorama"]["crop"]
trk = read_run_table(a.run, "tracks")
by_track: dict[int, list] = {}
for f, i, x1b, y1b, x2b, y2b in zip(trk["frame"], trk["track_id"], trk["x1"], trk["y1"], trk["x2"], trk["y2"]):
    by_track.setdefault(int(i), []).append((int(f), x1b, y1b, x2b, y2b))
colour = {"referee": REFEREE_HEX, "goalkeeper": KEEPER_HEX, "unassigned": NEUTRAL_HEX}
cap = cv2.VideoCapture(str(a.video or rep["video"]))
CW, CH = 120, 200
tiles = []
for r in rows:
    obs = by_track.get(r["track_id"], [])
    for j in range(a.per_track if obs else 0):
        f, bx1, by1, bx2, by2 = obs[int((j + 0.5) * len(obs) / a.per_track)]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        if not ok:
            continue
        cx, cy, h = (bx1 + bx2) / 2 + x0, (by1 + by2) / 2 + y0, max(by2 - by1, 40) * 1.6
        w = h * CW / CH
        xa, ya = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
        crop = cv2.resize(im[ya:int(ya + h), xa:int(xa + w)], (CW, CH), interpolation=cv2.INTER_AREA)
        bar = np.full((34, CW, 3), 30, np.uint8)
        cv2.putText(bar, f"#{r['track_id']} {r['kind']}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"role {r['role']} f{f}", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
        tile = np.vstack([bar, crop]); tile[:3] = hex_to_rgb(colour[r["kind"]])[::-1]     # colour band = what the drawings use
        tiles.append(tile)
if tiles:
    per_row = max(a.per_track, 6) if len(tiles) > 6 else len(tiles)
    while len(tiles) % per_row:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k:k + per_row]) for k in range(0, len(tiles), per_row)])
    out = a.out or a.run / "other_check.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, sheet.shape[1], "x", sheet.shape[0])
