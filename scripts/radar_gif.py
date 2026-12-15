"""Bird's-eye radar GIF of a fixed-panorama run: players on the pitch lines, ball in orange.
Usage: python scripts/radar_gif.py RUN_DIR [--start 7.6] [--seconds 10] [--fps 10] [--width 800]
           [--config configs/panorama.yaml] [--points configs/homography/panorama.yaml] [--out docs/media/radar.gif]
RUN_DIR needs the radar (panorama_radar.py), team_frames, appearance and ball tables. Players use the palette colour of
their team (--palette contrast|kit); referee yellow, goalkeeper grey (see radar.colour_roles). The ball is drawn only where it was detected and not flagged
suspicious; its pitch position comes from the points file's model. Pitch size comes from the points file."""
import argparse, sys
from pathlib import Path
import numpy as np, yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from panorama_homography import make_model
from futbol.io.sink import read_run_table
from futbol.radar import colour_roles, excluded_track_ids, pitch_lines
from futbol.colors import KEEPER_HEX, REFEREE_HEX, add_palette_arg, get_palette, is_ring, set_palette, team_hex

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--start", type=float, default=7.6); ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--fps", type=int, default=10); ap.add_argument("--width", type=int, default=800)
ap.add_argument("--config", default="configs/panorama.yaml"); ap.add_argument("--points", default="configs/homography/panorama.yaml")
ap.add_argument("--out", type=Path, default=Path("docs/media/radar.gif"))
add_palette_arg(ap)
a = ap.parse_args(); set_palette(a.palette); pal = get_palette()
from futbol.overrides import sync; sync(a.run, a.config)

pts = yaml.safe_load(open(a.points)); crop = yaml.safe_load(open(a.config))["panorama"]["crop"]
PL, PW = float(pts["pitch_length"]), float(pts["pitch_width"])
model = make_model(pts).fit(np.array([p["image"] for p in pts["points"]], float), np.array([p["pitch"] for p in pts["points"]], float))
radar, tf, ball = (read_run_table(a.run, k) for k in ("radar", "team_frames", "ball"))
roles = colour_roles(a.run)          # goalkeeper grey, referee yellow
excluded = excluded_track_ids(a.run)
fps_src = max(radar["frame"]) / max(radar["t"])                      # source frames per second
team_at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
by_frame = {}
for f, i, x, y in zip(radar["frame"], radar["track_id"], radar["px"], radar["py"]):
    if i not in excluded:
        by_frame.setdefault(int(f), []).append((int(i), x, y))
ball_at = {int(f): (x, y) for f, x, y, s, src in zip(ball["frame"], ball["x"], ball["y"], ball["suspicious"], ball["source"])
           if not s and src == "detected"}

M = 3.0                                                              # margin around the pitch, metres
scale = a.width / (PL + 2 * M); H = int(round((PW + 2 * M) * scale))
px = lambda x, y: ((x + M) * scale, (y + M) * scale)
base = Image.new("RGB", (a.width, H), pal.pitch_bg); d0 = ImageDraw.Draw(base)
for ln in pitch_lines(PL, PW):
    d0.line([px(*p) for p in ln], fill=pal.pitch_line, width=2)
frames, r = [], 0.0
for k in range(int(a.seconds * a.fps)):
    f = int(round((a.start + k / a.fps) * fps_src))
    im = base.copy(); d = ImageDraw.Draw(im)
    for i, x, y in by_frame.get(f, []):
        if -M <= x <= PL + M and -M <= y <= PW + M:
            tm = team_at.get((f, i), 2); c = team_hex(tm, roles.get(i, ""))
            cx, cy = px(x, y); r = 0.0125 * a.width
            if is_ring(tm, roles.get(i, "")):         # neutral "other" track: ring only, never yellow / grey
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline="#1f2933", width=5)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c, width=3)
            else:
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c, outline="#1f2933", width=1)
    if f in ball_at:
        bx, by = model.to_pitch(np.array([[ball_at[f][0] + crop[0], ball_at[f][1] + crop[1]]], float))[0]
        if -M <= bx <= PL + M and -M <= by <= PW + M:
            cx, cy = px(bx, by); rb = 0.009 * a.width
            d.ellipse([cx - rb, cy - rb, cx + rb, cy + rb], fill="#f08c00", outline="#1f2933", width=1)
    frames.append(im.quantize(colors=48, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
a.out.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True, disposal=1)
print(a.out, f"{a.out.stat().st_size / 1e6:.2f} MB", len(frames), "frames", a.width, "x", H)
