"""Doğruluk ölçümü için ön-etiket: kliplerden eşit aralıklı kareler + model tahminleri (COCO 1.0, CVAT).

Ne yapar (docs/12-etiketleme-rehberi.md):
  1. Her klipten eşit aralıklı N oyun karesi seçer. Oyun dışı kareler (yakın çekim, tekrar)
     kare filtresindeki yeşil oran eşiğiyle atlanır; --run verilirse o koşunun
     `frame_quality` tablosu kullanılır.
  2. Kareyi orijinal çözünürlükte JPEG yazar (etiket orijinal pikselde yapılır).
  3. RF-DETR (varsayılan ayarlar: Small, kişi 0,3, top 0,25) kareyi çalışma çözünürlüğünde
     görür; kutular orijinale çevrilir.
  4. Saha dışı kişiler (seyirci, kulübe, teknik alan) pitch.py ile elenir: etiketleme kuralı
     gereği onlar etiketlenmez. Elenen kişiler ön-etikete girmez.
  5. Rol İPUCU: --run verilirse koşunun takım renk merkezleriyle (report.json) forma rengi
     atanır. Takım A/B -> "player", diğer -> "referee". Kaleci de "diğer" çıkar: etiketçi
     kaleciyi "goalkeeper" yapar. --run yoksa herkes "player".
  6. Çıktı: <out>/images/*.jpg ve <out>/annotations/instances_default.json; ayrıca CVAT'a
     doğrudan yüklenecek <out>/prelabels_coco.zip (yalnız annotations klasörü).

Sınıflar (docs/10 ile aynı): player, goalkeeper, referee, ball.
Yayın görüntüsünden çıkan kareler YALNIZ Ar-Ge içindir, paylaşılmaz (CLAUDE.md).

Kullanım:
  python scripts/export_prelabels.py data/clips/clip_a.mp4 \\
      data/clips/clip_b.mp4 --n 20 \\
      --run runs/clip_a-... runs/clip_b-... \\
      --out data/labels/prelabels
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futbol.config import Config  # noqa: E402
from futbol.detect import BALL, PERSON  # noqa: E402
from futbol.frame_filter import green_ratio  # noqa: E402
from futbol.io.sink import read_run_table  # noqa: E402
from futbol.pitch import classify, field_mask, find_touchline  # noqa: E402
from futbol.team import OTHER, assign, torso_color  # noqa: E402

CATEGORIES = ["player", "goalkeeper", "referee", "ball"]
CAT_ID = {n: i + 1 for i, n in enumerate(CATEGORIES)}


def pick_frames(n_frames: int, n: int, ok: np.ndarray | None) -> list[int]:
    """0..n_frames-1 içinden (ok olanlardan) eşit aralıklı n kare."""
    cand = np.arange(n_frames) if ok is None else np.where(ok)[0]
    if len(cand) <= n:
        return [int(c) for c in cand]
    pos = np.linspace(0, len(cand) - 1, n + 2)[1:-1]   # baş ve son kareyi atla (geçiş olabilir)
    return sorted({int(cand[int(round(p))]) for p in pos})


def team_centers(run: Path) -> tuple[np.ndarray, float] | None:
    """Koşunun takım merkezleri (fit_teams ile aynı kural: en ağır iki küme, açık renk A)."""
    rep = json.loads((run / "report.json").read_text())
    tm = rep.get("team") or {}
    cl = tm.get("clusters") or []
    if len(cl) < 2:
        return None
    c = np.array([cl[0]["center_Lab"], cl[1]["center_Lab"]], np.float64)
    if c[1, 0] > c[0, 0]:
        c = c[::-1].copy()
    return c, float(tm["params"]["other_dist"])


def frame_ok_from_run(run: Path, n_frames: int) -> np.ndarray | None:
    fq = read_run_table(run, "frame_quality")
    if fq is None:
        return None
    ok = np.ones(n_frames, bool)
    for f, v in zip(fq["frame"], fq["ok"]):
        if f < n_frames:
            ok[int(f)] = bool(v)
    return ok


def to_coco_box(b) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in b)
    return [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--run", nargs="*", type=Path, default=[],
                   help="her klip için (aynı sırada) koşu klasörü: kare kalitesi ve takım renkleri")
    p.add_argument("--n", type=int, default=20, help="klip başına kare")
    p.add_argument("--out", type=Path, default=Path(f"data/labels/prelabels-{date.today():%Y%m%d}"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    a = p.parse_args(argv)
    if a.run and len(a.run) != len(a.clips):
        p.error("--run sayısı klip sayısıyla aynı olmalı")

    import cv2

    from futbol.detect import RFDETRDetector

    cfg = Config.load(a.config if a.config.exists() else None)
    d = cfg.detector
    det = RFDETRDetector(size=d.size, compile=False, dtype=d.dtype, models_dir=d.models_dir,
                         person_threshold=d.person_threshold, ball_threshold=d.ball_threshold)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "annotations").mkdir(parents=True, exist_ok=True)

    images, anns, summary = [], [], []
    scores: dict[str, float] = {}   # annotation id -> model güveni (CVAT'a gitmez; zor örnek seçimi için)
    for ci, clip in enumerate(a.clips):
        run = a.run[ci] if a.run else None
        with av.open(str(clip)) as c:
            s = c.streams.video[0]
            n_frames = s.frames or int(float(s.duration * s.time_base) * float(s.average_rate))
        ok = frame_ok_from_run(run, n_frames) if run else None
        if ok is None:                      # koşu yok: oyun karesi = yeşil oran eşiği (ilk geçiş)
            with av.open(str(clip)) as c:
                ok = np.array([green_ratio(fr.to_ndarray(format="rgb24")) >= cfg.frame_filter.green_min
                               for fr in c.decode(video=0)])
            n_frames = len(ok)
        tc = team_centers(run) if run else None
        want = set(pick_frames(n_frames, a.n, ok))
        taken, per_cls = 0, {k: 0 for k in CATEGORIES}
        with av.open(str(clip)) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if taken >= a.n:
                    break
                if i not in want:
                    continue
                img = fr.to_ndarray(format="rgb24")
                H, W = img.shape[:2]
                ww = cfg.source.work_width or W
                if ww < W:
                    work = cv2.resize(img, (ww, int(round(H * ww / W))), interpolation=cv2.INTER_AREA)
                else:
                    work = img
                sx = W / work.shape[1]
                dd = det.detect(work)
                boxes = dd.xyxy * sx
                name = f"{clip.stem}_f{i:05d}.jpg"
                cv2.imwrite(str(a.out / "images" / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                img_id = len(images) + 1
                images.append({"id": img_id, "file_name": name, "width": W, "height": H})
                pers = dd.cls == PERSON
                pb = boxes[pers]
                if len(pb):
                    mask, v, k = field_mask(img)
                    line = find_touchline(mask, v) if cfg.pitch.touchline else None
                    on, _ = classify(pb, mask, k, line, cfg.pitch.line_margin)
                else:
                    on = np.zeros(0, bool)
                pconf = dd.conf[pers]
                for b, cf, o in zip(pb, pconf, on):
                    if not o:
                        continue
                    cat = "player"
                    if tc is not None:
                        col = torso_color(img, tuple(b))
                        if col is not None and assign(col[0][None].astype(np.float64), tc[0], tc[1])[0] == OTHER:
                            cat = "referee"
                    per_cls[cat] += 1
                    bb = to_coco_box(b)
                    anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": CAT_ID[cat],
                                 "bbox": bb, "area": round(bb[2] * bb[3], 1), "iscrowd": 0})
                    scores[str(len(anns))] = round(float(cf), 3)
                for b, cf in zip(boxes[dd.cls == BALL], dd.conf[dd.cls == BALL]):
                    per_cls["ball"] += 1
                    bb = to_coco_box(b)
                    anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": CAT_ID["ball"],
                                 "bbox": bb, "area": round(bb[2] * bb[3], 1), "iscrowd": 0})
                    scores[str(len(anns))] = round(float(cf), 3)
                taken += 1
        summary.append({"clip": clip.name, "frames": taken, "labels": per_cls})

    coco = {"info": {"description": "futbol on-etiket (RF-DETR COCO, duzeltilecek)",
                     "date_created": f"{date.today()}"},
            "licenses": [], "images": images, "annotations": anns,
            "categories": [{"id": CAT_ID[n], "name": n, "supercategory": ""} for n in CATEGORIES]}
    ann_path = a.out / "annotations" / "instances_default.json"
    ann_path.write_text(json.dumps(coco, ensure_ascii=False))
    with zipfile.ZipFile(a.out / "prelabels_coco.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ann_path, "annotations/instances_default.json")
    (a.out / "scores.json").write_text(json.dumps(scores))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    print(f"{len(images)} kare, {len(anns)} kutu -> {a.out}")


if __name__ == "__main__":
    main()
