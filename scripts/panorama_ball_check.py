"""Contact sheet of 20 random selected-ball frames (14 trusted + 6 suspicious, seed 7) for a visual check.
Usage: python scripts/panorama_ball_check.py CLIP runs/panorama [--config configs/panorama.yaml]   -> runs/panorama/ball_check.jpg (+ ball_check.json)
Each tile: 128x128 crop of the original panorama around the selected ball, shown 2x, centre ring; caption = frame, conf."""
import argparse, json
from pathlib import Path
import cv2, numpy as np, yaml
from futbol.io.sink import read_run_table

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("run", type=Path); ap.add_argument("--config", default="configs/panorama.yaml")
a = ap.parse_args(); clip, run = a.clip, a.run
ball = read_run_table(run, "ball"); crop = yaml.safe_load(open(a.config))["panorama"]["crop"]
det = [i for i, s in enumerate(ball["source"]) if s == "detected"]          # real detections only (not ownership fills)
rng = np.random.default_rng(7)
sus = [i for i in det if ball["suspicious"][i]]; ok = [i for i in det if not ball["suspicious"][i]]
pick = [(i, "trusted") for i in rng.choice(ok, 14, replace=False)] + [(i, "suspicious") for i in rng.choice(sus, 6, replace=False)]
pick = [pick[k] for k in rng.permutation(len(pick))]
cap = cv2.VideoCapture(clip); tiles, meta = [], []
for i, kind in pick:
    f = int(ball["frame"][i]); cap.set(1, f); _, im = cap.read()
    x, y = int(ball["x"][i]) + crop[0], int(ball["y"][i]) + crop[1]
    pad = cv2.copyMakeBorder(im, 64, 64, 64, 64, cv2.BORDER_CONSTANT, value=0)
    c = cv2.resize(pad[y:y + 128, x:x + 128], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    col = (0, 200, 0) if kind == "trusted" else (0, 140, 255)
    cv2.circle(c, (128, 128), 26, col, 1, cv2.LINE_AA)
    c = cv2.copyMakeBorder(c, 6, 40, 6, 6, cv2.BORDER_CONSTANT, value=col)
    cv2.putText(c, f"f{f} conf {ball['conf'][i]:.2f}", (8, c.shape[0] - 24), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(c, kind.upper(), (8, c.shape[0] - 6), 0, 0.55, col, 1, cv2.LINE_AA)
    tiles.append(c); meta.append(dict(frame=f, conf=round(float(ball["conf"][i]), 2), kind=kind, x=x, y=y))
rows = [np.hstack(tiles[k:k + 5]) for k in range(0, 20, 5)]
cv2.imwrite(str(run / "ball_check.jpg"), np.vstack(rows)); json.dump(meta, open(run / "ball_check.json", "w"), indent=1)
print(len(sus), "suspicious /", len(ok), "trusted detected frames available")
