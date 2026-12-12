"""Fine-tune veri setinden test klipleriyle aynı maçtan gelen videoları çıkarıp ayrı bir kopya üretir.

Özgün veri setine dokunmaz. Çıktı klasörü RF-DETR'in beklediği yapıdadır
(train/valid/test + _annotations.coco.json); görüntüler yer kaplamasın diye sabit bağ (hardlink)
ile eklenir, olmazsa kopyalanır. `split.json`: bölüm başına kalan ve çıkarılan dosya adları.

Kullanım:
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
    """Dosya adının başındaki video kimliği: '2e57b9_7_7_png.rf.x.jpg' -> '2e57b9'."""
    return Path(file_name).name.split("_")[0]


def filter_coco(coco: dict, excluded: set[str]) -> tuple[dict, list[str]]:
    """Çıkarılan videoların görüntü ve kutularını atar; (yeni coco, atılan dosya adları)."""
    drop = {im["id"] for im in coco["images"] if video_id(im["file_name"]) in excluded}
    removed = [im["file_name"] for im in coco["images"] if im["id"] in drop]
    out = {**coco,
           "images": [im for im in coco["images"] if im["id"] not in drop],
           "annotations": [a for a in coco["annotations"] if a["image_id"] not in drop]}
    return out, removed


def make_split(dataset: Path, excluded: set[str], out: Path) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} boş değil; başka bir --out ver")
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
        raise SystemExit(f"{dataset} altında COCO bölümü yok")
    if excluded - seen:
        raise SystemExit(f"veri setinde hiç bulunmayan video kimliği: {sorted(excluded - seen)}")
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
        print(f"{split}: {len(s['kept'])} kare kaldı, {len(s['removed'])} çıkarıldı, {s['annotations']} kutu")


if __name__ == "__main__":
    main()
