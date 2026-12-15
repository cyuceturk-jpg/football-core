"""Full pipeline on the fixed panorama clip (no homography, passes or report).

Usage:
  python scripts/panorama_run.py detect CLIP CACHE.npz --weights W.pth   # slow: tiled RF-DETR once, raw detections cached
  python scripts/panorama_run.py run CLIP CACHE.npz [--config configs/panorama.yaml] [--out runs/panorama] [--weights W.pth]
`--weights` of `run` is only recorded in report.json (the report shows the weights folder name as the model).
`run` replays the cached detections through: pitch polygon -> BoT-SORT/ByteTrack -> team colours ->
window stages (team clustering, ball selection with static-candidate rule). The camera is fixed, so the
camera-motion, frame-filter and touchline stages of the broadcast pipeline are not used.
Panorama-only settings live in the `panorama:` block of the config (Config.load ignores it).
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import yaml

from futbol.config import Config
from futbol.detect import Detections, DetectionStage, RFDETRDetector, _nms
from futbol.io.sink import ParquetSink
from futbol.io.source import Frame, SourceInfo
from futbol.pipeline import FrameIndexStage, Pipeline


def tile_grid(w, h, tw, th, ov=0.2):
    xs = list(range(0, max(1, w - tw) + 1, int(tw * (1 - ov)))); ys = list(range(0, max(1, h - th) + 1, int(th * (1 - ov))))
    if xs[-1] + tw < w: xs.append(w - tw)
    if ys[-1] + th < h: ys.append(h - th)
    return [(x, y, min(w, x + tw), min(h, y + th)) for y in ys for x in xs]


def tiled_detect(det, img, tw, th, mag=1):
    """Detect on overlapping tiles, drop boxes cut by an inner tile edge, NMS per class."""
    h, w = img.shape[:2]
    X, C, K = [], [], []
    for x0, y0, x1, y1 in tile_grid(w, h, tw, th):
        t = np.ascontiguousarray(img[y0:y1, x0:x1])
        if mag > 1:
            t = cv2.resize(t, None, fx=mag, fy=mag, interpolation=cv2.INTER_CUBIC)
        d = det.detect(t)
        if not len(d):
            continue
        b = d.xyxy / mag + np.array([x0, y0, x0, y0], np.float32)
        m = 2.0
        cut = (((b[:, 0] <= x0 + m) & (x0 > 0)) | ((b[:, 2] >= x1 - m) & (x1 < w))
               | ((b[:, 1] <= y0 + m) & (y0 > 0)) | ((b[:, 3] >= y1 - m) & (y1 < h)))
        X.append(b[~cut]); C.append(d.conf[~cut]); K.append(d.cls[~cut])
    if not X:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, "<U6")
    X, C, K = np.concatenate(X), np.concatenate(C), np.concatenate(K)
    keep = np.concatenate([np.where(K == c)[0][_nms(X[K == c], C[K == c], 0.5)] for c in np.unique(K)])
    return X[keep].astype(np.float32), C[keep], K[keep]


class CropSource:
    """Frames of the pitch band only, full resolution, RGB."""
    def __init__(self, path, crop):
        self.cap = cv2.VideoCapture(str(path)); self.crop = crop
        x0, y0, x1, y1 = crop
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.full_size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.info = SourceInfo(width=x1 - x0, height=int(self.cap.get(4)), work_width=x1 - x0, work_height=y1 - y0,
                               fps=fps, duration_s=self.cap.get(7) / fps, codec="h264", hwaccel=None)
    def __iter__(self):
        x0, y0, x1, y1 = self.crop; i = 0
        while True:
            ok, bgr = self.cap.read()
            if not ok:
                return
            yield Frame(i, i / self.info.fps, cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)); i += 1
    def close(self): self.cap.release()


class CachedPolygonDetector:
    """Replays cached raw detections; person feet / ball centre outside the pitch polygon are dropped."""
    def __init__(self, cache, poly, tol_px=0.0, person_thr=0.3, ball_thr=0.25):
        z = np.load(cache); self.f, self.xyxy, self.conf, self.cls = z["f"], z["xyxy"], z["conf"], z["cls"]
        self.poly = np.array(poly, np.float32).reshape(-1, 1, 2); self.tol = tol_px
        self.thr = {0: person_thr, 1: ball_thr}; self.i = 0
        self.raw_persons = self.kept_persons = self.raw_balls = self.kept_balls = 0
    def _inside(self, x, y):
        return cv2.pointPolygonTest(self.poly, (float(x), float(y)), True) >= -self.tol
    def detect(self, image):
        m = self.f == self.i; self.i += 1
        b, c, k = self.xyxy[m], self.conf[m], self.cls[m]
        ok = np.array([s >= self.thr[int(kk)] for s, kk in zip(c, k)], bool)
        b, c, k = b[ok], c[ok], k[ok]
        keep = []
        for bb, kk in zip(b, k):
            pt = ((bb[0] + bb[2]) / 2, bb[3]) if kk == 0 else ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            keep.append(self._inside(*pt))
        keep = np.array(keep, bool) if len(b) else np.zeros(0, bool)
        self.raw_persons += int((k == 0).sum()); self.kept_persons += int(((k == 0) & keep).sum())
        self.raw_balls += int((k == 1).sum()); self.kept_balls += int(((k == 1) & keep).sum())
        names = np.where(k[keep] == 0, "person", "ball").astype("<U6")
        return Detections(b[keep].astype(np.float32), c[keep].astype(np.float32), names)


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["detect", "run"]); p.add_argument("clip"); p.add_argument("cache")
    p.add_argument("--config", default="configs/panorama.yaml"); p.add_argument("--out", default="runs/panorama")
    p.add_argument("--weights", help="fine-tuned RF-DETR Small checkpoint (required for `detect`)")
    a = p.parse_args()
    raw = yaml.safe_load(open(a.config)); pano = raw["panorama"]; crop = tuple(pano["crop"])
    if a.mode == "detect":
        if not a.weights:
            p.error("detect needs --weights")
        det = RFDETRDetector(size="small", weights=a.weights,
                             person_threshold=0.3, ball_threshold=0.25, compile=False)
        F, X, C, K = [], [], [], []
        src = CropSource(a.clip, crop); t0 = time.time()
        for fr in src:
            b, c, k = tiled_detect(det, fr.image, *pano["tile"])
            F += [fr.index] * len(c); X.append(b); C.append(c); K.append((k == "ball").astype(np.int8))
            if fr.index % 50 == 0: print(fr.index, f"{(time.time()-t0)/(fr.index+1):.2f} s/frame", flush=True)
        np.savez(a.cache, f=np.array(F), xyxy=np.concatenate(X), conf=np.concatenate(C), cls=np.concatenate(K),
                 crop=np.array(crop))
        return
    cfg = Config.load(a.config)
    ox, oy = crop[0], crop[1]
    poly = [(x - ox, y - oy) for x, y in pano["pitch_polygon"]]
    src = CropSource(a.clip, crop); info = src.info
    detector = CachedPolygonDetector(a.cache, poly, pano.get("polygon_tol_px", 0.0),
                                     cfg.detector.person_threshold, cfg.detector.ball_threshold)
    from futbol.track import TrackStage
    from futbol.team import TeamFeatureStage, TeamStage
    from futbol.ball import BallPossessionStage
    trk = TrackStage(info.fps, kind=cfg.tracker.kind, scale=(1.0, 1.0), lost_seconds=cfg.tracker.lost_seconds,
                     high_conf=cfg.tracker.high_conf, activation=cfg.tracker.activation)
    ex = pano.get("tracker_extra") or {}
    if ex:  # extra BoT-SORT/ByteTrack arguments the broadcast config does not expose
        import trackers
        cls = trackers.BoTSORTTracker if cfg.tracker.kind == "botsort" else trackers.ByteTrackTracker
        trk.tracker = cls(lost_track_buffer=max(1, round(cfg.tracker.lost_seconds * info.fps)), frame_rate=info.fps,
                          track_activation_threshold=cfg.tracker.activation,
                          high_conf_det_threshold=cfg.tracker.high_conf, **ex)
    stages = [FrameIndexStage(), DetectionStage(detector, scale=(1.0, 1.0), every_n=1), trk, TeamFeatureStage((1.0, 1.0))]
    t = cfg.team; b = cfg.ball
    wstages = [TeamStage(k=t.k, merge_dist=t.merge_dist, other_dist=t.other_dist, use_other_clusters=t.other_clusters),
               BallPossessionStage(b.max_gap_s, b.near_ratio, window_overlap_s=cfg.window.length_s - cfg.window.step_s,
                                   static_px=b.static_px, frame_height=info.height, fps=info.fps, flag_static=b.flag_static,
                                   hysteresis=b.hysteresis, unflag_near=b.unflag_near)]
    out = Path(a.out); import shutil; shutil.rmtree(out, ignore_errors=True)
    pipe = Pipeline(src, ParquetSink(out), frame_stages=stages, window_stages=wstages,
                    window_length_s=cfg.window.length_s, window_step_s=cfg.window.step_s, ring_seconds=1.0, ring_budget_mb=300)
    st = pipe.run()
    rep = dict(video=a.clip, config=dict(detector=dict(weights=a.weights)),
               source=dict(fps=info.fps, width=src.full_size[0], height=src.full_size[1]), frames=st.frames, wall_s=round(st.wall_s, 1), crop=crop, tracker_resets=trk.resets,
               polygon=dict(persons_raw=detector.raw_persons, persons_kept=detector.kept_persons,
                            balls_raw=detector.raw_balls, balls_kept=detector.kept_balls),
               team=wstages[0].summary(), ball=wstages[1].summary(st.frames))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str)); print("done", st.frames, round(st.wall_s, 1))

if __name__ == "__main__":
    main()
