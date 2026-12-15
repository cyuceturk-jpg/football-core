"""Panorama probe: person detect + track and ball detect only, on a cropped full-resolution clip.

Usage: python scripts/panorama_probe.py CLIP OUT_DIR VARIANT --weights W.pth [--crop X0 Y0 X1 Y1] [--frames N]
--crop: pitch band in panorama pixels (default: the whole frame).
VARIANT: native  = tiles at 768x560 px, native scale (about the model input size)
         x2      = tiles at 384x280 px, each magnified 2x before detection
No team, homography, pass or report stages. Crop is the pitch band only (no stands/bench).
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np

from futbol.detect import RFDETRDetector, Detections, _nms
from futbol.pipeline import Context
from futbol.io.source import Frame
from futbol.stream.ring_buffer import RingBuffer
from futbol.track import TrackStage

p = argparse.ArgumentParser()
p.add_argument("clip"); p.add_argument("out"); p.add_argument("variant", choices=["native", "x2"])
p.add_argument("--weights", required=True, help="fine-tuned RF-DETR Small checkpoint")
p.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
p.add_argument("--frames", type=int, default=0)
a = p.parse_args()

tw, th, mag = (768, 560, 1) if a.variant == "native" else (384, 280, 2)
det = RFDETRDetector(size="small", weights=a.weights,
                     person_threshold=0.3, ball_threshold=0.25, compile=False)

def grid(w, h, tw, th, ov=0.2):
    xs = list(range(0, max(1, w - tw) + 1, int(tw * (1 - ov)))); ys = list(range(0, max(1, h - th) + 1, int(th * (1 - ov))))
    if xs[-1] + tw < w: xs.append(w - tw)
    if ys[-1] + th < h: ys.append(h - th)
    return [(x, y, min(w, x + tw), min(h, y + th)) for y in ys for x in xs]

def detect(img):
    h, w = img.shape[:2]
    X, C, K = [], [], []
    for x0, y0, x1, y1 in grid(w, h, tw, th):
        t = np.ascontiguousarray(img[y0:y1, x0:x1])
        if mag > 1:
            t = cv2.resize(t, None, fx=mag, fy=mag, interpolation=cv2.INTER_CUBIC)
        d = det.detect(t)
        if not len(d): continue
        b = d.xyxy / mag + np.array([x0, y0, x0, y0], np.float32)
        m = 2.0  # drop boxes cut by an inner tile edge; the neighbouring tile sees them whole
        cut = (((b[:, 0] <= x0 + m) & (x0 > 0)) | ((b[:, 2] >= x1 - m) & (x1 < w))
               | ((b[:, 1] <= y0 + m) & (y0 > 0)) | ((b[:, 3] >= y1 - m) & (y1 < h)))
        X.append(b[~cut]); C.append(d.conf[~cut]); K.append(d.cls[~cut])
    if not X: return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, "<U6"))
    X, C, K = np.concatenate(X), np.concatenate(C), np.concatenate(K)
    keep = np.concatenate([np.where(K == c)[0][_nms(X[K == c], C[K == c], 0.5)] for c in np.unique(K)])
    return Detections(X[keep].astype(np.float32), C[keep], K[keep])

cap = cv2.VideoCapture(a.clip)
fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if a.frames: n = min(n, a.frames)
CROP = tuple(a.crop) if a.crop else (0, 0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
x0, y0, x1, y1 = CROP
trk = TrackStage(fps, kind="botsort", high_conf=0.35, activation=0.35)
ctx = Context(ring=None)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
persons, balls, tracks, ms = [], [], [], []
for i in range(n):
    ok, bgr = cap.read()
    if not ok: break
    img = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    d = detect(img)
    ctx.state["detections"] = d
    rows = trk.process(Frame(i, i / fps, img), ctx).get("tracks", [])
    ms.append(time.perf_counter() - t0)
    persons.append(int((d.cls == "person").sum()))
    balls.append([[*map(float, b), float(c)] for b, c, k in zip(d.xyxy, d.conf, d.cls) if k == "ball"])
    tracks.append([(int(r["track_id"]), [r.get("x1"), r.get("y1"), r.get("x2"), r.get("y2")]) for r in rows])
    if i % 50 == 0: print(i, n, f"{np.mean(ms)*1000:.0f} ms/frame", flush=True)
    if i < 3 or i % 25 == 0:
        pass
json.dump(dict(variant=a.variant, fps=fps, crop=CROP, persons=persons, balls=balls, tracks=tracks, ms=ms,
               tile=[tw, th, mag]), open(out / "result.json", "w"))
spans = {}
for f, tr in enumerate(tracks):
    for tid, _ in tr:
        s = spans.setdefault(tid, [f, f, 0]); s[1] = f; s[2] += 1
L = np.array([s[2] for s in spans.values()]) / fps
b25 = np.mean([len(b) > 0 for b in balls]); b50 = np.mean([any(x[4] >= .5 for x in b) for b in balls])
print(json.dumps(dict(variant=a.variant, frames=len(persons), persons_mean=round(float(np.mean(persons)), 1),
      persons_med=float(np.median(persons)), tracks=len(spans), track_len_mean_s=round(float(L.mean()), 1),
      track_len_med_s=round(float(np.median(L)), 1), tracks_over10s=int((L > 10).sum()),
      ball_pct_thr25=round(100 * b25, 1), ball_pct_thr50=round(100 * b50, 1),
      s_per_frame=round(float(np.mean(ms)), 2))))
