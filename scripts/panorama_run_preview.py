"""Preview frames of a panorama run: tracks coloured by team, selected ball, pitch polygon. Usage: panorama_run_preview.py [--config configs/panorama.yaml] CLIP RUN OUT_PREFIX FRAME:cx ..."""
import glob, sys, yaml
import cv2, numpy as np, pyarrow.parquet as pq
args = sys.argv[1:]; cfg_path = "configs/panorama.yaml"
if args[:1] == ["--config"]: cfg_path, args = args[1], args[2:]
clip, run, pre = args[:3]
L = lambda k: pq.read_table(sorted(glob.glob(f"{run}/{k}/*.parquet"))).to_pydict()
trk, ball, teams = L("tracks"), L("ball"), L("teams")
cfg = yaml.safe_load(open(cfg_path))["panorama"]; x0, y0, x1, y1 = cfg["crop"]
tm = dict(zip(teams["track_id"], teams["team"])); col = {0: (255, 160, 0), 1: (60, 60, 255), 2: (200, 200, 200)}  # BGR: A blue-ish, B red, other grey
cap = cv2.VideoCapture(clip)
for spec in args[3:]:
    f, cx = map(int, spec.split(":"))
    cap.set(1, f); _, im = cap.read(); im = im[y0:y1, x0:x1].copy()
    cv2.polylines(im, [(np.array(cfg["pitch_polygon"]) - [x0, y0]).astype(np.int32)], True, (0, 255, 255), 2)
    for i, fr in enumerate(trk["frame"]):
        if fr != f: continue
        c = col[tm.get(trk["track_id"][i], 2)]; b = [int(trk[k][i]) for k in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(im, b[:2], b[2:], c, 3); cv2.putText(im, f"{trk['track_id'][i]}", (b[0], b[1] - 5), 0, 0.8, c, 2)
    for i, fr in enumerate(ball["frame"]):
        if fr == f:
            p = (int(ball["x"][i]), int(ball["y"][i])); cv2.circle(im, p, 22, (0, 255, 0) if not ball["suspicious"][i] else (0, 165, 255), 3)
            cv2.putText(im, ball["source"][i] + (" SUSPECT" if ball["suspicious"][i] else ""), (p[0] + 26, p[1]), 0, 0.8, (0, 255, 0), 2)
    xs = min(max(cx - 700, 0), im.shape[1] - 1400); cv2.imwrite(f"{pre}_f{f}.jpg", im[:, xs:xs + 1400])
