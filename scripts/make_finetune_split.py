"""Make a separate copy of the fine-tuning dataset without the videos from the same match as the test clips.

The original dataset is not touched. The output folder has the structure RF-DETR expects
(train/valid/test + _annotations.coco.json); images are added as hard links so they take no extra
space, or copied if that fails. `split.json`: the file names kept and removed per split.

Usage:
    python scripts/make_finetune_split.py --dataset data/finetune/football-players-detection \
        --config exclude_videos.yaml --out data/finetune/football-players-detection-split
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import yaml


def video_id(file_name: str) -> str:
    """The video ID at the start of the file name: '2e57b9_7_7_png.rf.x.jpg' -> '2e57b9'."""
    return Path(file_name).name.split("_")[0]


def filter_coco(coco: dict, excluded: set[str]) -> tuple[dict, list[str]]:
    """Drop the images and boxes of the excluded videos; returns (new coco, removed file names)."""
    drop = {im["id"] for im in coco["images"] if video_id(im["file_name"]) in excluded}
    removed = [im["file_name"] for im in coco["images"] if im["id"] in drop]
    out = {**coco,
           "images": [im for im in coco["images"] if im["id"] not in drop],
           "annotations": [a for a in coco["annotations"] if a["image_id"] not in drop]}
    return out, removed


def make_split(dataset: Path, excluded: set[str], out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give a different --out")
    summary, seen = {}, set()
    for split in ("train", "valid", "test"):
        ann = dataset / split / "_annotations.coco.json"
        if not ann.exists():
            continue
        coco, removed = filter_coco(json.loads(ann.read_text()), excluded)
        seen |= {video_id(n) for n in removed}
        (out / split).mkdir(parents=True, exist_ok=True)
        for im in coco["images"]:
            src, dst = dataset / split / im["file_name"], out / split / im["file_name"]
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        (out / split / "_annotations.coco.json").write_text(json.dumps(coco))
        summary[split] = {"kept": sorted(im["file_name"] for im in coco["images"]),
                          "removed": sorted(removed), "annotations": len(coco["annotations"])}
    if not summary:
        raise SystemExit(f"no COCO split under {dataset}")
    if excluded - seen:
        raise SystemExit(f"video IDs not found in the dataset: {sorted(excluded - seen)}")
    (out / "split.json").write_text(json.dumps({"excluded_videos": sorted(excluded), **summary}, indent=1))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="YAML with an \"exclude\" mapping of video ids")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    excluded = set(yaml.safe_load(a.config.read_text())["exclude"])
    for split, s in make_split(a.dataset, excluded, a.out).items():
        print(f"{split}: {len(s['kept'])} frames kept, {len(s['removed'])} removed, {s['annotations']} boxes")


if __name__ == "__main__":
    main()
