"""Preview GIF of a fixed-panorama run: a fixed video window on the players, with team boxes and the ball ring.
Usage: python scripts/panorama_demo.py RUN_DIR [--start 7.6] [--seconds 10] [--fps 10] [--width 960]
           [--config configs/panorama.yaml] [--palette contrast|kit] [--out docs/media/demo.gif]
RUN_DIR needs the tracks, teams / team_frames, ball and radar tables (panorama_run.py, panorama_radar.py). Boxes use the
palette colour of the team with a dark edge (so a white kit stays visible); referee yellow, goalkeeper grey. The ball is
circled only where it was detected and not flagged suspicious. The window is as wide as the GIF aspect needs and
is fixed on the median x of the players, so the GIF stays small."""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futbol.colors import OUTLINE_HEX, add_palette_arg, hex_to_rgb, set_palette, team_rgb
from futbol.io.sink import read_run_table
from futbol.radar import colour_roles, excluded_track_ids

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--start", type=float, default=7.6); ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--fps", type=int, default=10); ap.add_argument("--width", type=int, default=960)
ap.add_argument("--aspect", type=float, default=960 / 297, help="GIF width / height")
ap.add_argument("--colors", type=int, default=64, help="GIF palette size (smaller file)")
ap.add_argument("--denoise", type=float, default=2.0, help="Gaussian blur sigma (source px) before drawing; 0 = off")
ap.add_argument("--config", default="configs/panorama.yaml")
ap.add_argument("--video", type=Path, help="default: the video path in the run's report.json")
ap.add_argument("--out", type=Path, default=Path("docs/media/demo.gif"))
add_palette_arg(ap)
a = ap.parse_args(); set_palette(a.palette)
from futbol.overrides import sync; sync(a.run, a.config)

rep = json.loads((a.run / "report.json").read_text())
x0, y0, x1, y1 = yaml.safe_load(open(a.config))["panorama"]["crop"]
cw, ch = x1 - x0, y1 - y0
win_w = min(cw, int(round(ch * a.aspect)))                      # window width in crop pixels
fps_src = float(rep["source"]["fps"])
trk, tf, ball = (read_run_table(a.run, k) for k in ("tracks", "team_frames", "ball"))
team_track = {int(i): int(t) for i, t in zip(*(read_run_table(a.run, "teams")[k] for k in ("track_id", "team")))}
team_at = {(int(f), int(i)): int(t) for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
roles, excluded = colour_roles(a.run), excluded_track_ids(a.run)
boxes: dict[int, list] = {}
for f, i, bx in zip(trk["frame"], trk["track_id"], zip(trk["x1"], trk["y1"], trk["x2"], trk["y2"])):
    if int(i) not in excluded:
        boxes.setdefault(int(f), []).append((int(i), bx))
balls = {int(f): (x, y) for f, x, y, s, src in zip(ball["frame"], ball["x"], ball["y"], ball["suspicious"], ball["source"])
         if not s and src == "detected"}

cap = cv2.VideoCapture(str(a.video or rep["video"]))
n_out = int(a.seconds * a.fps)
frames_idx = [int(round((a.start + k / a.fps) * fps_src)) for k in range(n_out)]
# Window centre: median player x over the whole range. The window stays FIXED: a static background compresses
# to a few MB, a scrolling one does not.
raw = [(b[0] + b[2]) / 2 for f in frames_idx for _, b in boxes.get(f, [])]
centre = np.full(n_out, float(np.median(raw)) if raw else cw / 2)
H = int(round(a.width / a.aspect)); scale = a.width / win_w
edge = hex_to_rgb(OUTLINE_HEX)
out = []
for n, f in enumerate(frames_idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
    if not ok:
        break
    im = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    if a.denoise:                          # sensor noise would change every pixel of every frame and bloat the GIF
        im = cv2.GaussianBlur(im, (0, 0), a.denoise)
    for tid, b in boxes.get(f, []):
        c = team_rgb(team_at.get((f, tid), team_track.get(tid, 2)), roles.get(tid, ""))
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(im, p1, p2, edge, 8); cv2.rectangle(im, p1, p2, c, 4)      # dark edge, then the team colour
    if f in balls:
        cv2.circle(im, (int(balls[f][0]), int(balls[f][1])), 22, (240, 235, 190), 4, cv2.LINE_AA)
    xs = int(min(max(centre[n] - win_w / 2, 0), cw - win_w))
    view = cv2.resize(im[:, xs:xs + win_w], (a.width, H), interpolation=cv2.INTER_AREA)
    out.append(Image.fromarray(view))
# One shared GIF palette, built from a few frames plus a strip of the marker colours (so MEDIANCUT keeps them).
from futbol.colors import KEEPER_HEX, REFEREE_HEX
marks = [team_rgb(0), team_rgb(1), hex_to_rgb(REFEREE_HEX), hex_to_rgb(KEEPER_HEX), edge, (240, 235, 190)]
strip = Image.new("RGB", (a.width, 40))
for j, m in enumerate(marks):
    strip.paste(Image.new("RGB", (a.width // len(marks), 40), m), (j * (a.width // len(marks)), 0))
sample = out[:: max(1, len(out) // 8)]
board = Image.new("RGB", (a.width, H * len(sample) + 40 * 6))
for j, im in enumerate(sample):
    board.paste(im, (0, j * H))
for j in range(6):
    board.paste(strip, (0, H * len(sample) + 40 * j))
pal = board.quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in out]
a.out.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True, disposal=1)
print(a.out, f"{a.out.stat().st_size / 1e6:.2f} MB", len(frames), "frames", a.width, "x", H)
