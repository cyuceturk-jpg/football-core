"""Measure new fine-tuned weights side by side with a baseline (the same evaluation each time).

Steps: (1) eval_detection on the ground truth (default + tiled), (2) futbol-bench on the clips
(no --preview), (3) measure the ball selected by the pipeline against the ground truth, (4) write a markdown table with the baseline results.
The resolution is read from train_info.json / training_config.json next to the weights.

Usage:
  .venv/bin/python scripts/compare_ft.py models/ft/<run>/checkpoint_best_total.pth --name new --gt <instances_default.json> --tags <ball_tags.csv> --clips <clip_a> <clip_b>
  (--skip-bench: skip the bench runs and use the newest runs)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Ground truth, ball tags and clip names are supplied on the command line (none ship with the repo).
# Baseline (previous run) is passed with --baseline-eval / --baseline-pipe; fps is read from its own report.


def sh(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def newest_run(clip: str, since: float) -> Path:
    runs = [p for p in (ROOT / "runs").glob(f"{clip}-*") if p.stat().st_mtime >= since]
    if not runs:
        raise SystemExit(f"no new run found for {clip}")
    return max(runs, key=lambda p: p.stat().st_mtime)


def metrics(ev: dict) -> dict:
    out = {}
    for var, tag in (("default", ""), ("tiles", " + tiles")):
        v = ev["variants"][var]
        b = v["ball_iou50"]
        sub = b["subsets"]["<10 px"]
        out[f"person AP50{tag}"] = v["person"]["ap50"]
        out[f"person recall{tag}"] = v["person"]["recall"]
        out[f"player / goalkeeper / referee AP50{tag}"] = "/".join(f"{v['role_metrics'][r]['ap50']:.3f}" for r in
                                                           ("player", "goalkeeper", "referee"))
        out[f"ball AP50 (IoU 0.5){tag}"] = b["ap50"]
        out[f"ball recall{tag}"] = b["recall"]
        out[f"ball precision{tag}"] = b["precision"]
        out[f"small ball <10 px{tag}"] = f"{sub['found']}/{sub['n_gt']}"
        out[f"mAP50 four classes{tag}"] = v["map50_four_class"]
    return out


def fmt(x) -> str:
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("weights", type=Path)
    p.add_argument("--name", default="new")
    p.add_argument("--gt", type=Path, required=True, help="COCO ground truth (instances_default.json)")
    p.add_argument("--tags", type=Path, required=True, help="ball tags CSV: image,blurred,airborne")
    p.add_argument("--clips", nargs="+", required=True, help="clip names (data/clips/<name>.mp4)")
    p.add_argument("--baseline-eval", type=Path, help="eval_detection JSON of the baseline model")
    p.add_argument("--baseline-pipe", type=Path, help="pipeline-ball JSON of the baseline model")
    p.add_argument("--baseline-name", default="baseline")
    p.add_argument("--skip-bench", action="store_true")
    a = p.parse_args()
    w = a.weights if a.weights.is_absolute() else ROOT / a.weights
    if not w.exists():
        raise SystemExit(f"weights not found: {w}")
    py = sys.executable
    ev_path = ROOT / f"runs/eval/{a.name}_40.json"

    sh([py, "scripts/eval_detection.py", str(a.gt), "--tags", str(a.tags), "--weights", str(w),
        "--out", str(ev_path)])

    since = time.time()
    if not a.skip_bench:
        for c in a.clips:
            sh([py, "-m", "futbol.bench", f"data/clips/{c}.mp4", "--weights", str(w)])
        since = since - 1
    else:
        since = 0.0
    runs = [newest_run(c, since) for c in a.clips]

    from eval_detection import load_coco, run_ball

    pipe = run_ball(runs, load_coco(a.gt))
    fps = [json.loads((r / "report.json").read_text())["fps"] for r in runs]
    (ROOT / f"runs/eval/{a.name}_pipe.json").write_text(json.dumps({"runs": [str(r) for r in runs], **pipe}, indent=1))

    # Table: baseline column only when a baseline was given.
    new_m = metrics(json.loads(ev_path.read_text()))
    base = a.baseline_eval is not None and a.baseline_pipe is not None
    if base:
        old_m = metrics(json.loads(a.baseline_eval.read_text()))
        old_d = json.loads(a.baseline_pipe.read_text())
        old_p = old_d.get("pipeline_ball", old_d)
        lines = [f"| | {a.baseline_name} | {a.name} |", "|---|---|---|"]
        lines += [f"| {k} | {fmt(old_m[k])} | {fmt(new_m[k])} |" for k in new_m]
    else:
        lines = [f"| | {a.name} |", "|---|---|"]
        lines += [f"| {k} | {fmt(new_m[k])} |" for k in new_m]
    for label, key in (("pipeline: correct ball", "found"), ("pipeline: wrong", "wrong"), ("pipeline: no output", "none")):
        lines.append(f"| {label} | " + (f"{old_p[key]} | " if base else "") + f"{pipe[key]} |")
    lines.append("| speed, frames/s per clip | " + (" / ".join(map(str, fps)) if not base else "- | " + " / ".join(map(str, fps))) + " |")
    table = "\n".join(lines)
    out = ROOT / f"runs/eval/comparison_{a.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n")
    print("\n" + table + f"\n\n-> {out}")


if __name__ == "__main__":
    main()
