"""Pipeline-level person measurement and before/after for off-pitch official exclusion (radar.py `excluded`).

Input: a hand-corrected ground truth (COCO) and runs on which `futbol-radar` has been run. The boxes of the track
table in the GT frames are matched with the GT persons (IoU 0.5, greedy). "before": all tracks. "after": the tracks in the
`excluded` table removed. Class: the track's majority role (tracks.role).

Usage:
  python scripts/eval_officials.py data/labels/gt-20261211/annotations/instances_default.json \\
      --run runs/<keeper run> runs/<pass run> --out runs/eval/officials.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futbol.evaluate import iou_matrix  # noqa: E402
from futbol.io.sink import read_run_table  # noqa: E402
from futbol.radar import excluded_track_ids, track_roles  # noqa: E402

ROLES = ["player", "goalkeeper", "referee"]
NAME = re.compile(r"^(?P<clip>.+)_f(?P<frame>\d+)\.jpg$")


def load_gt(path: Path) -> dict[str, list[tuple[np.ndarray, str]]]:
    d = json.loads(path.read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    files = {i["id"]: i["file_name"] for i in d["images"]}
    out: dict[str, list] = {f: [] for f in files.values()}
    for a in d["annotations"]:
        if names[a["category_id"]] in ROLES:
            x, y, w, h = a["bbox"]
            out[files[a["image_id"]]].append((np.array([x, y, x + w, y + h], float), names[a["category_id"]]))
    return out


def match_frame(tracks: list[dict], gts: list) -> list[tuple[int, int]]:
    """(track index, gt index) pairs; greedy by confidence, IoU >= 0.5."""
    if not tracks or not gts:
        return []
    m = iou_matrix(np.array([[t["x1"], t["y1"], t["x2"], t["y2"]] for t in tracks]),
                   np.array([g[0] for g in gts]))
    pairs, used_t, used_g = [], set(), set()
    for i in np.argsort([-t["conf"] for t in tracks]):
        j = int(np.argmax(np.where([k in used_g for k in range(len(gts))], -1, m[i])))
        if j not in used_g and m[i, j] >= 0.5:
            pairs.append((int(i), j))
            used_t.add(int(i))
            used_g.add(j)
    return pairs


def evaluate(gt, runs: list[Path]) -> dict:
    by_clip = {}
    for run in runs:
        clip = run.name.rsplit("-", 2)[0]
        trk = read_run_table(run, "tracks")
        rows: dict[int, list[dict]] = {}
        for i in range(len(trk["frame"])):
            rows.setdefault(int(trk["frame"][i]), []).append({k: trk[k][i] for k in trk})
        by_clip[clip] = (rows, track_roles(trk), excluded_track_ids(run))
    res = {m: {"tp": Counter(), "fp": Counter(), "fn": Counter()} for m in ("before", "after")}
    fp_roles = {m: Counter() for m in res}
    removed = {"tp": Counter(), "fp": Counter()}
    for f, g in gt.items():
        m = NAME.match(f)
        if not m or m["clip"] not in by_clip:
            continue
        rows, roles, excl = by_clip[m["clip"]]
        tracks = rows.get(int(m["frame"]), [])
        for mode in res:
            ts = [t for t in tracks if mode == "before" or int(t["track_id"]) not in excl]
            pairs = match_frame(ts, g)
            hit_t = {i for i, _ in pairs}
            hit_g = {j for _, j in pairs}
            for i, j in pairs:
                res[mode]["tp"][g[j][1]] += 1
            for j, (_, role) in enumerate(g):
                if j not in hit_g:
                    res[mode]["fn"][role] += 1
            for i, t in enumerate(ts):
                if i not in hit_t:
                    r = roles.get(int(t["track_id"])) or "no_role"
                    res[mode]["fp"][r] += 1
                    fp_roles[mode][r] += 1
        # effect of the excluded tracks: how many right and how many wrong boxes were removed
        pairs = match_frame(tracks, g)
        hit_t = {i for i, _ in pairs}
        for i, t in enumerate(tracks):
            if int(t["track_id"]) in excl:
                removed["tp" if i in hit_t else "fp"][roles.get(int(t["track_id"])) or "no_role"] += 1
    out = {}
    for mode, r in res.items():
        tp, fp, fn = sum(r["tp"].values()), sum(r["fp"].values()), sum(r["fn"].values())
        out[mode] = {"tp": tp, "fp": fp, "fn": fn,
                     "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                     "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                     "tp_by_gt_role": dict(r["tp"]), "fn_by_gt_role": dict(r["fn"]),
                     "fp_by_track_role": dict(r["fp"])}
    out["removed_boxes"] = {"matched_gt": dict(removed["tp"]), "unmatched": dict(removed["fp"])}
    out["excluded_tracks"] = {k: sorted(v[2]) for k, v in by_clip.items()}
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("gt", type=Path)
    p.add_argument("--run", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    result = evaluate(load_gt(a.gt), a.run)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
