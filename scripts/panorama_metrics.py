"""Metrics of a panorama run. Usage: panorama_metrics.py runs/panorama [fps]"""
import glob, json, sys
import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]; fps = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
def load(k):
    f = sorted(glob.glob(f"{d}/{k}/*.parquet")); return pq.read_table(f).to_pydict() if f else {}
rep = json.load(open(f"{d}/report.json")); n = rep["frames"]
det, trk, ball, teams = load("detections"), load("tracks"), load("ball"), load("teams")
seen = set(); pc = np.zeros(n, int)
for f, c, x, y in zip(det["frame"], det["cls"], det["x1"], det["y1"]):
    if c == "person" and (f, x, y) not in seen: seen.add((f, x, y)); pc[f] += 1
tp = np.zeros(n, int); span = {}
for f, tid in zip(trk["frame"], trk["track_id"]):
    tp[f] += 1; s = span.setdefault(tid, [f, f, 0]); s[1] = f; s[2] += 1
dur = np.array([(b - a + 1) / fps for a, b, _ in span.values()]); cov = np.array([c / fps for _, _, c in span.values()])
bf = {}
for f, s in zip(ball.get("frame", []), ball.get("suspicious", [])): bf[f] = s
per = np.zeros(n, int)
for f in ball.get("frame", []): per[f] += 1
tm = {}
for t, team in zip(teams.get("track_id", []), teams.get("team", [])): tm[t] = team
long_ids = [t for t, (a, b, c) in span.items() if (b - a + 1) / fps > 10]
cnt = lambda ids: {k: sum(1 for t in ids if tm.get(t) == v) for k, v in (("A", 0), ("B", 1), ("other", 2))}
print(json.dumps(dict(
    persons_per_frame_mean=round(float(pc.mean()), 1), persons_med=float(np.median(pc)), persons_min=int(pc.min()), persons_max=int(pc.max()),
    tracked_per_frame_mean=round(float(tp.mean()), 1),
    tracks=len(span), tracks_over10s=len(long_ids), tracks_over30s=int((dur > 30).sum()), tracks_under1s=int((dur < 1).sum()),
    track_len_median_s=round(float(np.median(dur)), 1), track_len_mean_s=round(float(dur.mean()), 1),
    long_track_len_median_s=round(float(np.median(dur[dur > 10])), 1) if (dur > 10).any() else None,
    ball_selected_pct=round(100 * len(bf) / n, 1), ball_trusted_pct=round(100 * sum(1 for s in bf.values() if not s) / n, 1),
    ball_suspicious_pct=round(100 * sum(1 for s in bf.values() if s) / n, 1), ball_max_per_frame=int(per.max()),
    teams_all_tracks=cnt(span), teams_long_tracks=cnt(long_ids), team_clusters=rep["team"]["clusters"],
    polygon=rep["polygon"], resets=rep["tracker_resets"])))
