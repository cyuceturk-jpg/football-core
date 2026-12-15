"""Export "not a ball" (hard negative) candidate frames for fine-tuning (R&D only).

From the frames flagged suspicious in a run's `ball` table (a static candidate: most likely the penalty
spot) and the ball candidates in the `detections` table, writes frames at original resolution + pre-labels
in COCO format. All pre-labels are of class "ball_candidate": in CVAT they are reviewed, the ones that are
a real ball are changed to `ball`, and the remaining boxes are DELETED (a penalty spot left unlabelled =
hard negative). Broadcast footage: not to be used in a product / public weights.

Usage:
    python scripts/export_hard_negatives.py runs/<run> --out data/hard_negatives/<name> [--every 10]
"""
import argparse
import glob
import json
from pathlib import Path

import av
import cv2
import pyarrow.parquet as pq

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--every", type=int, default=10, help="every n frames in suspicious stretches")
a = p.parse_args()

r = json.loads((a.run / "report.json").read_text())
ball = pq.read_table(sorted(glob.glob(str(a.run / "ball" / "*.parquet")))).to_pydict()
susp = sorted({f for f, s in zip(ball["frame"], ball["suspicious"]) if s})
pick = set(susp[:: a.every])
det = pq.read_table(sorted(glob.glob(str(a.run / "detections" / "*.parquet")))).to_pydict()
boxes = {}
for f, c, x1, y1, x2, y2 in zip(det["frame"], det["cls"], det["x1"], det["y1"], det["x2"], det["y2"]):
    if c == "ball" and f in pick:
        boxes.setdefault(f, []).append([x1, y1, x2 - x1, y2 - y1])

(a.out / "images").mkdir(parents=True, exist_ok=True)
coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "ball_candidate"}]}
start = (r.get("clip") or {}).get("start_s") or 0.0
with av.open(r["video"]) as c:
    for i, fr in enumerate(c.decode(video=0)):
        # If the run started with --start the frame index is shifted (approximate; assumes a constant fps).
        f = i - int(round(start * r["source"]["fps"]))
        if f in pick:
            name = f"{Path(r['video']).stem}_{f:06d}.jpg"
            cv2.imwrite(str(a.out / "images" / name), fr.to_ndarray(format="bgr24"))
            img_id = len(coco["images"]) + 1
            coco["images"].append({"id": img_id, "file_name": name, "width": fr.width, "height": fr.height})
            for b in boxes.get(f, []):
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id,
                                            "category_id": 1, "bbox": [round(v, 1) for v in b],
                                            "area": round(b[2] * b[3], 1), "iscrowd": 0})
        if f > max(pick, default=-1):
            break
(a.out / "annotations.coco.json").write_text(json.dumps(coco))
print(f"{len(coco['images'])} frames, {len(coco['annotations'])} candidate boxes -> {a.out}")
