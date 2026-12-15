"""Detection accuracy: precision, recall, AP50 on hand-corrected frames.

The input is exactly what the pipeline sees: the frame is read from the video, downscaled to the working
width, given to RF-DETR, and off-pitch people are removed with pitch.py. If there is no video, the JPEG in
--images is used. For AP the predictions are collected with a very low threshold; precision/recall are
computed at the pipeline's thresholds (person 0.3, ball 0.25).

Usage:
  python scripts/eval_detection.py data/labels/gt-20261211/annotations/instances_default.json \\
      --tags configs/ground_truth/ball_tags_40.csv \\
      --prelabels data/labels/prelabels-20261211/annotations/instances_default.json \\
      --run runs/clip_a-... runs/clip_b-... \\
      --out runs/eval/baseline.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futbol.config import Config  # noqa: E402
from futbol.detect import BALL, PERSON  # noqa: E402
from futbol.evaluate import average_precision, iou_matrix, match, precision_recall, wilson  # noqa: E402
from futbol.io.sink import read_run_table  # noqa: E402
from futbol.io.source import VideoFileSource  # noqa: E402
from futbol.pitch import classify, field_mask, find_touchline  # noqa: E402

ROLES = ["player", "goalkeeper", "referee"]
NAME = re.compile(r"^(?P<clip>.+)_f(?P<frame>\d+)\.jpg$")


def load_coco(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """image name -> class name -> (N, 4) xyxy."""
    d = json.loads(path.read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    files = {i["id"]: i["file_name"] for i in d["images"]}
    out = {f: {c: [] for c in names.values()} for f in files.values()}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        out[files[a["image_id"]]][names[a["category_id"]]].append([x, y, x + w, y + h])
    return {f: {c: np.array(b, float).reshape(-1, 4) for c, b in v.items()} for f, v in out.items()}


def load_frames(files: list[str], clips: Path, image_dir: dict[str, Path], work_width: int | None):
    """image name -> (working frame RGB, working->original scale)."""
    out: dict[str, tuple[np.ndarray, float]] = {}
    by_clip: dict[str, dict[int, str]] = {}
    for f in files:
        m = NAME.match(f)
        if m and (clips / f"{m['clip']}.mp4").exists():
            by_clip.setdefault(m["clip"], {})[int(m["frame"])] = f
    for clip, want in by_clip.items():
        with VideoFileSource(clips / f"{clip}.mp4", work_width=work_width, hwaccel=False) as src:
            scale = src.info.width / src.info.work_width
            for fr in src:
                if fr.index in want:
                    out[want[fr.index]] = (fr.image, scale)
                if fr.index >= max(want):
                    break
    rest = [f for f in files if f not in out]
    if rest:
        import cv2

        for f in rest:
            img = cv2.cvtColor(cv2.imread(str(image_dir[f] / f)), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            s = 1.0
            if work_width and work_width < w:
                s = w / work_width
                img = cv2.resize(img, (work_width, int(round(h / s))), interpolation=cv2.INTER_AREA)
            out[f] = (img, s)
        print(f"warning: {len(rest)} frames were read from JPEG, not from the video", file=sys.stderr)
    return out


def predict(detector, frames, cfg: Config):
    """image -> {cls: (boxes in original px, confidence, on pitch)}."""
    out = {}
    for name, (img, s) in frames.items():
        d = detector.detect(img)
        boxes = d.xyxy * s
        per = d.cls == PERSON
        mask, v, k = field_mask(img)
        line = find_touchline(mask, v) if cfg.pitch.touchline else None
        on, _ = classify(boxes[per], mask, k * s, line, cfg.pitch.line_margin)
        out[name] = {PERSON: (boxes[per], d.conf[per], np.asarray(on, bool)),
                     BALL: (boxes[~per], d.conf[~per], np.ones(int((~per).sum()), bool))}
        if d.role is not None:
            out[name]["role"] = d.role[per]
    return out


def evaluate(preds, gt, tags, cfg: Config, use_pitch: bool) -> dict:
    thr_p, thr_b = cfg.detector.person_threshold, cfg.detector.ball_threshold
    pp = {f: (v[PERSON][0][v[PERSON][2] | (not use_pitch)], v[PERSON][1][v[PERSON][2] | (not use_pitch)])
          for f, v in preds.items()}
    pb = {f: (v[BALL][0], v[BALL][1]) for f, v in preds.items()}
    gp = {f: np.concatenate([g[r] for r in ROLES]) for f, g in gt.items()}
    role = {f: np.concatenate([[r] * len(g[r]) for r in ROLES]) for f, g in gt.items()}
    gb = {f: g["ball"] for f, g in gt.items()}

    res: dict = {}
    m = match(pp, gp, 0.5)
    res["person"] = precision_recall(m, thr_p) | {"ap50": average_precision(m)}
    found = {f: m.gt_conf[f] >= thr_p for f in gt}
    res["role_recall"] = {}
    for r in ROLES:
        k = sum(int(found[f][role[f] == r].sum()) for f in gt)
        n = sum(int((role[f] == r).sum()) for f in gt)
        res["role_recall"][r] = {"found": k, "n_gt": n, "recall": k / n if n else float("nan")}

    # By box height (a distant player is small), in original 1080p pixels.
    res["person_by_height"] = {}
    for label, lo, hi in (("<50 px", 0, 50), ("50-80 px", 50, 80), (">=80 px", 80, 1e9)):
        k = n = 0
        for f in gt:
            h = gp[f][:, 3] - gp[f][:, 1]
            sel = (h >= lo) & (h < hi)
            k, n = k + int(found[f][sel].sum()), n + int(sel.sum())
        res["person_by_height"][label] = {"found": k, "n_gt": n, "recall": k / n if n else float("nan")}

    has_roles = any("role" in v for v in preds.values())
    if has_roles:
        res["role_metrics"] = {}
        for r in ROLES:
            sel = {f: (v[PERSON][2] | (not use_pitch)) & (v.get("role", np.zeros(len(v[PERSON][1]), "<U10")) == r)
                   for f, v in preds.items()}
            mr = match({f: (v[PERSON][0][sel[f]], v[PERSON][1][sel[f]]) for f, v in preds.items()},
                       {f: g[r] for f, g in gt.items()}, 0.5)
            res["role_metrics"][r] = precision_recall(mr, thr_p) | {"ap50": average_precision(mr)}
    else:
        # Fake four classes: the model does not separate roles; as if all persons were called "player".
        m4 = match(pp, {f: g["player"] for f, g in gt.items()}, 0.5)
        res["player_if_all_person_is_player"] = precision_recall(m4, thr_p) | {"ap50": average_precision(m4)}

    for iou in (0.5, 0.3):
        mb = match(pb, gb, iou)
        key = f"ball_iou{int(iou * 100)}"
        r = precision_recall(mb, thr_b) | {"ap50": average_precision(mb)}
        r["recall_ci95"] = wilson(r["tp"], r["n_gt"])
        hit = {f: mb.gt_conf[f] >= thr_b for f in gt}
        r["subsets"] = {}
        for sub in ("blurred", "airborne", "blurred_or_airborne", "clear", "<10 px", ">=10 px"):
            k = n = 0
            for f in gt:
                for j, b in enumerate(gb[f]):
                    t = tags.get(f, {"blurred": "no", "airborne": "no"})
                    bl, air = t["blurred"] == "yes", t["airborne"] == "yes"
                    small = max(b[2] - b[0], b[3] - b[1]) < 10
                    inside = {"blurred": bl, "airborne": air, "blurred_or_airborne": bl or air,
                              "clear": not (bl or air), "<10 px": small, ">=10 px": not small}[sub]
                    if inside:
                        n, k = n + 1, k + int(hit[f][j])
            r["subsets"][sub] = {"found": k, "n_gt": n, "recall": k / n if n else float("nan")}
        res[key] = r
    res["map50_person_ball"] = float(np.mean([res["person"]["ap50"], res["ball_iou50"]["ap50"]]))
    role_ap = ([res["role_metrics"][r]["ap50"] for r in ROLES] if has_roles
               else [res["player_if_all_person_is_player"]["ap50"], 0.0, 0.0])
    res["map50_four_class"] = float(np.nanmean(role_ap + [res["ball_iou50"]["ap50"]]))
    return res


def run_ball(runs: list[Path], gt, tol_px: float = 20.0) -> dict:
    """The ball selected by the pipeline (including gap filling), by centre distance."""
    tables = {}
    for run in runs:
        clip = json.loads((run / "report.json").read_text())
        name = run.name.rsplit("-", 2)[0]
        t = read_run_table(run, "ball")
        if t is None or not clip:
            continue
        tables[name] = {int(f): (x, y, src, sus) for f, x, y, src, sus in
                        zip(t["frame"], t["x"], t["y"], t["source"], t["suspicious"])}
    out = {"n_gt": 0, "found": 0, "wrong": 0, "none": 0, "found_filled": 0,
           "frames_without_ball": 0, "output_on_frames_without_ball": 0}
    for f, g in gt.items():
        m = NAME.match(f)
        if not m or m["clip"] not in tables:
            continue
        row = tables[m["clip"]].get(int(m["frame"]))
        if row is not None and (row[3] or not np.isfinite(row[0])):
            row = None                      # a "suspicious" candidate does not count in the pipeline
        if not len(g["ball"]):
            out["frames_without_ball"] += 1
            out["output_on_frames_without_ball"] += row is not None
            continue
        out["n_gt"] += 1
        if row is None:
            out["none"] += 1
            continue
        c = (g["ball"][:, :2] + g["ball"][:, 2:]) / 2
        if np.min(np.hypot(c[:, 0] - row[0], c[:, 1] - row[1])) <= tol_px:
            out["found"] += 1
            out["found_filled"] += row[2] != "detected"
        else:
            out["wrong"] += 1
            out.setdefault("wrong_frames", []).append(
                {"image": f, "x": round(float(row[0])), "y": round(float(row[1])), "source": str(row[2])})
    return out


def label_origin(gt, prelabels: Path) -> dict:
    """How much of the ground truth is identical to the pre-labels (a measure of the anchoring effect)."""
    pre = load_coco(prelabels)
    out = {}
    for group, classes, pre_classes in (("person", ROLES, ["player", "referee", "goalkeeper"]),
                                        ("ball", ["ball"], ["ball"])):
        same = total = pre_total = 0
        for f, g in gt.items():
            a = np.concatenate([g[c] for c in classes])
            b = np.concatenate([pre.get(f, {}).get(c, np.zeros((0, 4))) for c in pre_classes])
            total, pre_total = total + len(a), pre_total + len(b)
            same += int(sum((np.abs(b - box).max(1) <= 0.6).any() for box in a)) if len(b) else 0
        out[group] = {"gt": total, "unchanged": same, "added": total - same,
                      "prelabel": pre_total, "removed": pre_total - same}
    return out


def mistakes(preds, gt, cfg: Config) -> list[dict]:
    """Mistakes of the default pipeline (for checking): unmatched predictions and missed labels."""
    out = []
    for f, g in gt.items():
        for cls, truth, thr, iou in ((PERSON, np.concatenate([g[r] for r in ROLES]),
                                      cfg.detector.person_threshold, 0.5),
                                     (BALL, g["ball"], cfg.detector.ball_threshold, 0.3)):
            boxes, conf, on = preds[f][cls]
            sel = on & (conf >= thr)
            boxes, conf = boxes[sel], conf[sel]
            roles = preds[f].get("role") if cls == PERSON else None
            roles = roles[sel] if roles is not None else None
            m = match({f: (boxes, conf)}, {f: truth}, iou)
            for tp, (_, i) in zip(m.tp, m.pred_ref):
                if not tp:
                    best = float(iou_matrix(boxes[i], truth).max()) if len(truth) else 0.0
                    out.append({"image": f, "cls": cls, "type": "fp", "box": boxes[i].round(1).tolist(),
                                "conf": round(float(conf[i]), 3), "best_iou": round(best, 2)}
                               | ({"role": str(roles[i])} if roles is not None else {}))
            for j, c in enumerate(m.gt_conf[f]):
                if c < 0:
                    out.append({"image": f, "cls": cls, "type": "fn", "box": truth[j].round(1).tolist()})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("gt", type=Path, nargs="+",
                   help="COCO label files; with more than one, images are read from each file's own folder")
    p.add_argument("--images", type=Path, default=Path("data/labels/prelabels-20261211/images"))
    p.add_argument("--clips", type=Path, default=Path("data/clips"))
    p.add_argument("--tags", type=Path, help="ball tags: image,blurred,airborne")
    p.add_argument("--prelabels", type=Path)
    p.add_argument("--run", nargs="*", type=Path, default=[], help="also measure the ball selected by the pipeline")
    p.add_argument("--run-tiles", nargs="*", type=Path, default=[], help="the same, for runs with tiling")
    p.add_argument("--weights", type=Path, help="fine-tuned weights (.pth); COCO if empty")
    p.add_argument("--tiles", type=float, default=0.5, help="band height of the tiled variant (0: skip)")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--out", type=Path, default=Path("runs/eval/detection.json"))
    a = p.parse_args(argv)

    from futbol.detect import RFDETRDetector, TiledDetector

    cfg = Config.load(a.config if a.config.exists() else None)
    gt, image_dir = {}, {}
    for path in a.gt:
        part = load_coco(path)
        gt |= part
        image_dir |= dict.fromkeys(part, a.images if len(a.gt) == 1 else path.parent)
    tags = {}
    if a.tags:
        with a.tags.open() as fh:
            tags = {r["image"]: r for r in csv.DictReader(fh)}
    frames = load_frames(sorted(gt), a.clips, image_dir, cfg.source.work_width)
    d = cfg.detector
    base = RFDETRDetector(size=d.size, compile=d.compile, dtype=d.dtype, models_dir=d.models_dir,
                          person_threshold=0.01, ball_threshold=0.01,
                          weights=a.weights or d.weights)
    preds = predict(base, frames, cfg)
    result = {"model": base.name, "frames": len(gt),
              "thresholds": {"person": d.person_threshold, "ball": d.ball_threshold},
              "variants": {"default": evaluate(preds, gt, tags, cfg, use_pitch=True),
                           "no_pitch_filter": evaluate(preds, gt, tags, cfg, use_pitch=False)}}
    if a.tiles:
        tiled = TiledDetector(base, rows=(0.0, a.tiles), cols=d.tile_cols, overlap=d.tile_overlap)
        tiled_preds = predict(tiled, frames, cfg)
        result["variants"]["tiles"] = evaluate(tiled_preds, gt, tags, cfg, use_pitch=True)
        result["mistakes_tiles"] = mistakes(tiled_preds, gt, cfg)
    clips = sorted({m["clip"] for f in gt if (m := NAME.match(f))})
    result["per_clip"] = {c: evaluate({f: v for f, v in preds.items() if f.startswith(c + "_f")},
                                      {f: v for f, v in gt.items() if f.startswith(c + "_f")},
                                      tags, cfg, use_pitch=True) for c in clips}
    if a.run:
        result["pipeline_ball"] = run_ball(a.run, gt)
    if a.run_tiles:
        result["pipeline_ball_tiles"] = run_ball(a.run_tiles, gt)
    if a.prelabels:
        result["label_origin"] = label_origin(gt, a.prelabels)
    result["mistakes"] = mistakes(preds, gt, cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("mistakes")}, indent=1, ensure_ascii=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
