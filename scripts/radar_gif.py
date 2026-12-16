"""Bird's-eye radar GIF of a fixed-panorama run: players on the pitch lines, ball in orange.
Usage: python scripts/radar_gif.py RUN_DIR [--start 7.6] [--seconds 10] [--fps 10] [--width 800]
           [--config configs/panorama.yaml] [--points configs/homography/panorama.yaml] [--out docs/media/radar.gif]
RUN_DIR needs the radar (panorama_radar.py), team_frames, appearance and ball tables. Players use the palette colour of
their team (--palette contrast|kit); referee yellow, goalkeeper grey (see radar.colour_roles). The ball is drawn only where it was detected and not flagged
suspicious; its pitch position comes from the points file's model. Pitch size comes from the points file.
Drawing only: player positions are smoothed in time (the `viz:` block of --config: smooth_s window in seconds, 0 = raw;
fill_gap_frames; ball_smooth_s, default 0). The team colour of a marker is a temporal vote per track (the `team_vote:` block;
futbol.team_vote: overlapping boxes ignored, +-1 s majority, hysteresis; --no-vote = stored labels; manual overrides win).
The statistics read the raw radar table and are not affected. Markers are
drawn 3x oversampled with a thin dark contour and slightly transparent, so players standing close stay distinguishable."""
import argparse, sys
from pathlib import Path
import numpy as np, yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

sys.path.insert(0, str(Path(__file__).parent))
from panorama_homography import make_model
from futbol.config import Config
from futbol.io.sink import read_run_table
from futbol.radar import colour_roles, excluded_track_ids, pitch_lines
from futbol.smoothing import smooth_tracks
from futbol.team_vote import team_frames_voted
from futbol.colors import KEEPER_HEX, REFEREE_HEX, add_palette_arg, get_palette, hex_to_rgb, is_ring, set_palette, team_hex

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--start", type=float, default=7.6); ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--fps", type=int, default=10); ap.add_argument("--width", type=int, default=800)
ap.add_argument("--config", default="configs/panorama.yaml"); ap.add_argument("--points", default="configs/homography/panorama.yaml")
ap.add_argument("--out", type=Path, default=Path("docs/media/radar.gif"))
ap.add_argument("--smooth-s", type=float, help="override viz.smooth_s of the config (0 = raw positions)")
ap.add_argument("--no-vote", action="store_true", help="draw the stored per-frame team labels (no temporal vote)")
ap.add_argument("--colors", type=int, default=64, help="GIF palette size")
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
cfg = Config.load(a.config); viz, vote = cfg.viz, cfg.team_vote
if a.no_vote:
    vote.window_s = 0.0
voted = team_frames_voted(a.run, vote.window_s, vote.switch_share, vote.overlap_iou)   # None = off / no data
if voted is not None:                                                # drawing uses the voted labels (overrides kept)
    tf = voted
team_at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
smooth_s = viz.smooth_s if a.smooth_s is None else a.smooth_s
keep = [k for k, i in enumerate(radar["track_id"]) if int(i) not in excluded]
by_frame = smooth_tracks([radar["frame"][k] for k in keep], [radar["track_id"][k] for k in keep],
                         [radar["px"][k] for k in keep], [radar["py"][k] for k in keep],
                         fps_src, window_s=smooth_s, fill_gap=viz.fill_gap_frames)      # drawing only
ball_at = {int(f): (x, y) for f, x, y, s, src in zip(ball["frame"], ball["x"], ball["y"], ball["suspicious"], ball["source"])
           if not s and src == "detected"}

ball_pitch = {}                                                      # frame -> ball position on the pitch (m)
for f, (bx, by) in ball_at.items():
    ball_pitch[f] = tuple(model.to_pitch(np.array([[bx + crop[0], by + crop[1]]], float))[0])
if viz.ball_smooth_s > 0 and len(ball_pitch) > 2:            # optional, off by default; only frames that had a ball
    fs = sorted(ball_pitch)
    sm = smooth_tracks(fs, [0] * len(fs), [ball_pitch[f][0] for f in fs], [ball_pitch[f][1] for f in fs],
                       fps_src, window_s=viz.ball_smooth_s, fill_gap=0)
    ball_pitch = {f: (x, y) for f in fs for _, x, y in sm[f]}

M = 3.0                                                              # margin around the pitch, metres
scale = a.width / (PL + 2 * M); H = int(round((PW + 2 * M) * scale))
px = lambda x, y: ((x + M) * scale, (y + M) * scale)
SS = 3                                                               # oversampling: smooth edges, sub-pixel positions
base = Image.new("RGB", (a.width * SS, H * SS), pal.pitch_bg); d0 = ImageDraw.Draw(base)
for ln in pitch_lines(PL, PW):
    d0.line([(u * SS, v * SS) for u, v in (px(*p) for p in ln)], fill=pal.pitch_line, width=2 * SS)
R = 0.0125 * a.width                                                 # marker radius (output px), unchanged
ALPHA = 230                                                          # ~90 % opaque: overlapping players show through


def marker(img, cx, cy, tm, role):
    """One player marker on `img` (RGBA, oversampled): a small tile, composited so that overlaps blend."""
    c = hex_to_rgb(team_hex(tm, role)); dark = hex_to_rgb("#1f2933"); r = R * SS; pad = 4 * SS
    tile = Image.new("RGBA", (int(2 * r + 2 * pad), int(2 * r + 2 * pad)), (0, 0, 0, 0)); dt = ImageDraw.Draw(tile)
    box = [pad, pad, pad + 2 * r, pad + 2 * r]
    if is_ring(tm, role):         # neutral "other" track: ring only, never yellow / grey
        dt.ellipse(box, outline=(*dark, ALPHA), width=5 * SS); dt.ellipse(box, outline=(*c, ALPHA), width=3 * SS)
    else:                         # thin dark contour keeps a white kit visible and separates close players
        dt.ellipse(box, fill=(*c, ALPHA), outline=(*dark, 255), width=int(1.5 * SS))
    img.alpha_composite(tile, (int(cx * SS - r - pad), int(cy * SS - r - pad)))


out = []
for k in range(int(a.seconds * a.fps)):
    f = int(round((a.start + k / a.fps) * fps_src))
    im = base.convert("RGBA")
    for i, x, y in sorted(by_frame.get(f, []), key=lambda t: t[2]):        # far side first, near side on top
        if -M <= x <= PL + M and -M <= y <= PW + M:
            marker(im, *px(x, y), team_at.get((f, i), 2), roles.get(i, ""))
    if f in ball_pitch:
        bx, by = ball_pitch[f]
        if -M <= bx <= PL + M and -M <= by <= PW + M:
            cx, cy = px(bx, by); rb = 0.009 * a.width * SS
            d = ImageDraw.Draw(im)
            d.ellipse([cx * SS - rb, cy * SS - rb, cx * SS + rb, cy * SS + rb], fill="#f08c00", outline="#1f2933", width=SS)
    out.append(im.convert("RGB").resize((a.width, H), Image.LANCZOS))
# One shared palette for the whole GIF (a per-frame palette changes colours from frame to frame = flicker), built from
# a few frames plus a strip of the marker colours so that MEDIANCUT keeps them.
from futbol.colors import team_rgb
marks = [team_rgb(0), team_rgb(1), hex_to_rgb(REFEREE_HEX), hex_to_rgb(KEEPER_HEX), hex_to_rgb("#1f2933"), hex_to_rgb("#f08c00")]
sample = out[:: max(1, len(out) // 8)]
board = Image.new("RGB", (a.width, H * len(sample) + 20 * len(marks)))
for j, fr in enumerate(sample):
    board.paste(fr, (0, j * H))
for j, m in enumerate(marks):
    board.paste(Image.new("RGB", (a.width, 20), m), (0, H * len(sample) + 20 * j))
gpal = board.quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
frames = [fr.quantize(palette=gpal, dither=Image.Dither.NONE) for fr in out]
a.out.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True, disposal=1)
print(a.out, f"{a.out.stat().st_size / 1e6:.2f} MB", len(frames), "frames", a.width, "x", H, f"(position smoothing {smooth_s:g} s)")
