"""Panorama speed statistics with a stricter speed filter. Panorama scripts only; futbol.stats is untouched.
Usage: python scripts/panorama_stats.py runs/panorama      (needs player_stats_v1.csv = the futbol.stats output)
Method: positions per track segment (gap > 0.5 s starts a new one) -> median(5 frames) + 1 s moving average
(futbol.stats.smooth_track) -> per-frame step speed; steps above VMAX (10 m/s = 36 km/h) are dropped; max speed and
sprints come from these smoothed, filtered speeds. Sprint = >= 7 m/s (25.2 km/h) for >= 1 s without a dropped step."""
import csv, json, sys
from pathlib import Path
import numpy as np
from futbol.io.sink import read_run_table
from futbol.stats import smooth_track
from futbol.radar import L, W

VMAX, SPRINT_MS, SPRINT_S, GAP_S = 10.0, 7.0, 1.0, 0.5

def _segments(t, xy):
    o = np.argsort(t); t, xy = t[o], xy[o]
    b = np.where(np.diff(t) > GAP_S)[0] + 1
    return [(a, c) for a, c in zip(np.split(t, b), np.split(xy, b)) if len(a) >= 2]

def track_speed(t, xy, fps, vmax=VMAX):
    dist = dur = vtop = vstep = 0.0; w = max(2, int(round(fps)))
    for st, sx in _segments(t, xy):
        s = smooth_track(st, sx, fps, 1.0); step = np.linalg.norm(np.diff(s, axis=0), axis=1)
        v = step / np.maximum(np.diff(st), 1e-6); ok = v <= vmax
        dist += float(step[ok].sum()); dur += float(st[-1] - st[0])
        if ok.any(): vstep = max(vstep, float(v[ok].max()))
        if len(v) >= w:                      # sustained top speed: best 1 s mean of the filtered speeds (>= 80 % valid steps)
            vv = np.where(ok, v, 0.0); c = np.convolve(vv, np.ones(w), "valid") / w; good = np.convolve(ok.astype(float), np.ones(w), "valid") / w >= 0.8
            if good.any(): vtop = max(vtop, float(c[good].max()))
    return {"distance_m": dist, "duration_s": dur, "max_speed_ms": vtop, "max_step_ms": vstep}

def sprints(t, xy, fps, vmax=VMAX):
    n, dist = 0, 0.0
    for st, sx in _segments(t, xy):
        s = smooth_track(st, sx, fps, 1.0); step = np.linalg.norm(np.diff(s, axis=0), axis=1)
        v = step / np.maximum(np.diff(st), 1e-6); fast = (v >= SPRINT_MS) & (v <= vmax); start = None
        for k in range(len(fast) + 1):
            if k < len(fast) and fast[k]: start = k if start is None else start
            elif start is not None:
                if st[k] - st[start] >= SPRINT_S: n += 1; dist += float(step[start:k].sum())
                start = None
    return n, dist

def raw_max(t, xy):                         # no smoothing, no filter: what the unfiltered step speed would say
    best = 0.0
    for st, sx in _segments(t, xy): best = max(best, float((np.linalg.norm(np.diff(sx, axis=0), axis=1) / np.maximum(np.diff(st), 1e-6)).max()))
    return best

if __name__ == "__main__":
    run = Path(sys.argv[1]); fps = json.load(open(run / "report.json"))["source"]["fps"]
    radar = read_run_table(run, "radar"); tid, t = np.array(radar["track_id"]), np.array(radar["t"]); xy = np.c_[radar["px"], radar["py"]]
    inside = (xy[:, 0] >= -3) & (xy[:, 0] <= L + 3) & (xy[:, 1] >= -3) & (xy[:, 1] <= W + 3)
    old = list(csv.DictReader(open(run / "player_stats_v1.csv"))); new, raw = [], []
    for r in old:
        m = (tid == int(r["track_id"])) & inside; d = track_speed(t[m], xy[m], fps); n, sm = sprints(t[m], xy[m], fps)
        raw.append(3.6 * raw_max(t[m], xy[m]))
        new.append({**r, "distance_m_yaklasik": round(d["distance_m"], 1), "avg_speed_kmh_yaklasik": round(3.6 * d["distance_m"] / max(d["duration_s"], 1e-6), 1),
                    "max_speed_kmh_yaklasik": round(3.6 * d["max_speed_ms"], 1), "max_step_kmh": round(3.6 * d["max_step_ms"], 1), "sprints": n, "sprint_m": round(sm, 1)})
    with open(run / "player_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(new[0])); w.writeheader(); w.writerows(new)
    dist = lambda a: dict(n=len(a), median=round(float(np.median(a)), 1), p90=round(float(np.percentile(a, 90)), 1), max=round(float(max(a)), 1),
                          over25=int(sum(x > 25.2 for x in a)), over30=int(sum(x > 30 for x in a)))
    o = [float(r["max_speed_kmh_yaklasik"]) for r in old]; nw = [r["max_speed_kmh_yaklasik"] for r in new]; ns = [r["max_step_kmh"] for r in new]
    out = {"unit": "km/h, top speed per track", "raw_unsmoothed_unfiltered": dist(raw), "old_smoothed_cap43": dist(o), "new_step_peak_cap36": dist(ns), "new_sustained_1s": dist(nw),
           "tracks_changed_step_peak": int(sum(abs(a - b) > 0.05 for a, b in zip(o, ns))), "sprints_total": int(sum(r["sprints"] for r in new)),
           "tracks_with_sprint": int(sum(r["sprints"] > 0 for r in new)), "sprint_def": "smoothed speed >= 25.2 km/h for >= 1 s"}
    (run / "speed_comparison.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
