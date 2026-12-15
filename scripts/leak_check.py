"""Data-leak check: do our test clips come from matches in the fine-tuning dataset?

The fine-tuning dataset (Roboflow football-players-detection, DFL Kaggle videos) and our test clips
(broadcast footage) can come from the same source. If frames from the same match are in training, the test
score comes out optimistic. Three signatures are compared:

  1. Scene (dHash, 64 bit): almost the same frame. Hamming <= 10 -> same scene (a certain leak).
  2. Stadium: HSV histogram of the band ABOVE the pitch mask (stands, advertising boards), correlation.
     High if the stadium is the same (the colour/lettering of the boards is specific to a stadium); on its own it does not say "same match".
  3. Kits: from the player boxes in the frame (the "player" label in the dataset), the Lab centres of the two teams
     (team.py fit_teams), and the matching distance to the clip's centres (the smaller of the two pairings).
Decision (a guess; the thresholds were tried on our own clips): dHash <= 10 -> "same_scene";
stadium >= 0.85 and kit <= 16 -> "same_match_likely"; stadium >= 0.85 -> "same_stadium"; otherwise "different".
Suspects are written side by side on a contact sheet (jpg): the final decision is made BY EYE.

Usage:
    python scripts/leak_check.py --dataset <COCO folder> --runs runs/<run1> runs/<run2> --out <folder>
<COCO folder>: a Roboflow COCO export (_annotations.coco.json under train/valid/test) or
a single folder (_annotations.coco.json + images).
"""
import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

from futbol.io.source import VideoFileSource
from futbol.pitch import field_mask
from futbol.team import _dist, fit_teams, torso_color


def dhash(rgb: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def stadium_hist(rgb: np.ndarray) -> np.ndarray | None:
    """HSV histogram of the band above the pitch (stands + boards)."""
    mask, _, k = field_mask(rgb, 320)
    rows = np.where(mask.mean(1) > 0.5)[0]
    top = int(rows[0] * k) if len(rows) else 0
    band = rgb[: max(top, 1)]
    if top < rgb.shape[0] * 0.08:          # no stands visible (the camera looks down)
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(band), cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def kit_centers(rgb: np.ndarray, boxes: list) -> np.ndarray | None:
    cols, w = [], []
    for b in boxes:
        r = torso_color(rgb, b)
        if r is not None:
            cols.append(r[0])
            w.append(1.0)
    if len(cols) < 6:
        return None
    try:
        c, _ = fit_teams(np.array(cols, float), np.array(w), k=3)
    except ValueError:
        return None
    return c


def kit_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float("inf")
    d1 = _dist(a[0:1], b[0:1])[0, 0] + _dist(a[1:2], b[1:2])[0, 0]
    d2 = _dist(a[0:1], b[1:2])[0, 0] + _dist(a[1:2], b[0:1])[0, 0]
    return float(min(d1, d2) / 2)


def signature(rgb, boxes):
    return {"dhash": dhash(rgb), "stadium": stadium_hist(rgb), "kit": kit_centers(rgb, boxes)}


def compare(s1, s2) -> dict:
    ham = bin(s1["dhash"] ^ s2["dhash"]).count("1")
    st = (float(cv2.compareHist(s1["stadium"].astype(np.float32), s2["stadium"].astype(np.float32),
                                cv2.HISTCMP_CORREL))
          if s1["stadium"] is not None and s2["stadium"] is not None else float("nan"))
    kit = kit_distance(s1["kit"], s2["kit"])
    if ham <= 10:
        verdict = "same_scene"
    elif st >= 0.85 and kit <= 16:
        verdict = "same_match_likely"
    elif st >= 0.85:
        verdict = "same_stadium"
    else:
        verdict = "different"
    return {"hamming": ham, "stadium_corr": round(st, 3), "kit_dist": round(kit, 1), "verdict": verdict}


def load_dataset(root: Path, max_images: int | None):
    files = sorted(glob.glob(str(root / "**" / "_annotations.coco.json"), recursive=True)) or \
        sorted(glob.glob(str(root / "*.json")))
    for jf in files:
        c = json.load(open(jf))
        names = {k["id"]: k["name"] for k in c["categories"]}
        boxes: dict[int, list] = {}
        for a in c["annotations"]:
            if names[a["category_id"]] in ("player", "person"):
                x, y, w, h = a["bbox"]
                boxes.setdefault(a["image_id"], []).append((x, y, x + w, y + h))
        for im in c["images"][: max_images]:
            p = Path(jf).parent / im["file_name"]
            if not p.exists():
                p = Path(jf).parent / "images" / im["file_name"]
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            yield str(p), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), boxes.get(im["id"], [])


def clip_frames(run: Path, every_s: float, min_t: float = 0.0):
    """One frame every every_s seconds from the run's video + the track boxes in that frame (original pixels)."""
    import pyarrow.parquet as pq

    r = json.load(open(run / "report.json"))
    t = pq.read_table(sorted(glob.glob(str(run / "tracks" / "*.parquet")))).to_pydict()
    by: dict[int, list] = {}
    for f, x1, y1, x2, y2 in zip(t["frame"], t["x1"], t["y1"], t["x2"], t["y2"]):
        by.setdefault(f, []).append((x1, y1, x2, y2))
    step = max(1, int(round(every_s * r["source"]["fps"])))
    with VideoFileSource(r["video"], work_width=None, hwaccel=False) as src:
        for fr in src:
            if fr.index % step == 0 and fr.t >= min_t:
                yield f"{Path(r['video']).stem}#{fr.index}", fr.image, by.get(fr.index, [])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--every-s", type=float, default=2.0)
    p.add_argument("--max-images", type=int)
    p.add_argument("--min-t", type=float, default=0.0, help="only frames of the clip after this second")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ds = [(name, signature(rgb, b), cv2.resize(rgb, (320, 180))) for name, rgb, b in
          load_dataset(a.dataset, a.max_images)]
    print(f"dataset: {len(ds)} frames")
    report = {}
    for run in a.runs:
        best: dict[str, tuple] = {}
        clip_name = None
        for name, rgb, boxes in clip_frames(run, a.every_s, a.min_t):
            clip_name = name.split("#")[0]
            s = signature(rgb, boxes)
            thumb = cv2.resize(rgb, (320, 180))
            for dname, ds_sig, dthumb in ds:
                c = compare(s, ds_sig)
                score = (-c["hamming"] if c["verdict"] == "same_scene" else 0, c["stadium_corr"] if c["stadium_corr"] == c["stadium_corr"] else -1, -c["kit_dist"])
                if dname not in best or score > best[dname][0]:
                    best[dname] = (score, c, name, thumb, dthumb)
        ranked = sorted(best.values(), key=lambda v: v[0], reverse=True)
        counts: dict[str, int] = {}
        for v in best.values():
            counts[v[1]["verdict"]] = counts.get(v[1]["verdict"], 0) + 1
        report[clip_name] = {"verdict_counts": counts,
                             "top": [{"clip_frame": v[2], **v[1]} for v in ranked[:10]]}
        rows = [np.hstack([v[3], v[4]]) for v in ranked[:6]]
        for i, v in enumerate(ranked[:6]):
            cv2.putText(rows[i], f"{v[1]['verdict']} ham={v[1]['hamming']} st={v[1]['stadium_corr']} kit={v[1]['kit_dist']}",
                        (5, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        if rows:
            cv2.imwrite(str(a.out / f"{clip_name}_matches.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        print(clip_name, counts)
    (a.out / "leak_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("report:", a.out / "leak_report.json")


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    main()
