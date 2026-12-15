"""Contact sheet of every track longer than 10 s: one video crop per track (at the middle of the track), with the track
number, team (A / B / other) and duration underneath, 5 columns. Use it to fill the manual lists in the config
(goalkeeper_tracks / referee_tracks / ignore_tracks); it does not change them.
Usage: python scripts/tracks_check.py RUN_DIR [--config configs/panorama.yaml] [--min-s 10] [--out RUN_DIR/tracks_check.jpg]
The colour band above each crop is the team colour of the palette (grey = goalkeeper list, yellow = referee list)."""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futbol.colors import add_palette_arg, hex_to_rgb, set_palette, team_hex
from futbol.io.sink import read_run_table
from futbol.overrides import for_run, sync

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--config", default="configs/panorama.yaml")
ap.add_argument("--min-s", type=float, default=10.0)
ap.add_argument("--video", type=Path, help="default: the video path in the run's report.json")
ap.add_argument("--out", type=Path)
add_palette_arg(ap)
a = ap.parse_args(); set_palette(a.palette)
ov = sync(a.run, a.config)

rep = json.loads((a.run / "report.json").read_text())
x0, y0 = yaml.safe_load(open(a.config))["panorama"]["crop"][:2]
trk, teams = read_run_table(a.run, "tracks"), read_run_table(a.run, "teams")
votes: dict[int, list[int]] = {}
for i, t in zip(teams["track_id"], teams["team"]):
    votes.setdefault(int(i), []).append(int(t))
team_of = {i: int(np.bincount(v).argmax()) for i, v in votes.items()}
obs: dict[int, list] = {}
for t, f, i, *b in zip(trk["t"], trk["frame"], trk["track_id"], trk["x1"], trk["y1"], trk["x2"], trk["y2"]):
    obs.setdefault(int(i), []).append((float(t), int(f), *b))
rows = sorted((i, o) for i, o in obs.items() if o[-1][0] - o[0][0] >= a.min_s)

cap = cv2.VideoCapture(str(a.video or rep["video"]))
CW, CH, LAB, COLS = 200, 300, 56, 5
tiles = []
for i, o in rows:
    t0, f, bx1, by1, bx2, by2 = o[len(o) // 2]                                  # middle of the track
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
    crop = np.zeros((CH, CW, 3), np.uint8)
    if ok:
        cx, cy, h = (bx1 + bx2) / 2 + x0, (by1 + by2) / 2 + y0, max(by2 - by1, 40) * 1.7
        w = h * CW / CH
        xa, ya = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
        crop = cv2.resize(im[ya:int(ya + h), xa:int(xa + w)], (CW, CH), interpolation=cv2.INTER_CUBIC)
    team = "other" if i in ov.non_team else {0: "A", 1: "B"}.get(team_of.get(i, 2), "other")
    role = "goalkeeper" if i in ov.goalkeeper else "referee" if i in ov.referee else ""
    lab = np.full((LAB, CW, 3), 24, np.uint8)
    cv2.putText(lab, f"#{i}  team {team}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(lab, f"{o[-1][0] - o[0][0]:.1f} s" + (f"  [{role}]" if role else ""), (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (210, 210, 210), 1, cv2.LINE_AA)
    tile = np.vstack([crop, lab])
    tile[:5] = hex_to_rgb(team_hex(team_of.get(i, 2) if i not in ov.non_team else 2, role))[::-1]   # BGR band
    cv2.rectangle(tile, (0, 0), (CW - 1, CH + LAB - 1), (0, 0, 0), 1)
    tiles.append(tile)
while len(tiles) % COLS:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[k:k + COLS]) for k in range(0, len(tiles), COLS)])
out = a.out or a.run / "tracks_check.jpg"
cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(out, f"{len(rows)} tracks", sheet.shape[1], "x", sheet.shape[0])
