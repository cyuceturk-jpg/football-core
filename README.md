# football-core

[![tests](https://github.com/cyuceturk-jpg/football-core/actions/workflows/tests.yml/badge.svg)](https://github.com/cyuceturk-jpg/football-core/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Türkçe](README.tr.md)

Single-camera football analytics. It reads a match or training video and writes per-frame tables (players, ball, teams), a pitch radar, heat maps, passes and a one-page HTML report. Video is processed as a stream, so memory stays flat on long clips.

Pipeline: RF-DETR detection → BoT-SORT tracking → camera motion → team split by shirt colour → ball stage → hand-set homography to pitch metres → stats.

## Demo

Fixed-panorama clip: detection, tracking and teams (left), pitch radar (right), and the one-page report. All numbers are approximate; see Known limits.

![Preview and radar](docs/media/demo.gif)

![Pitch radar](docs/media/radar.gif)

<img src="docs/media/report.png" alt="Match report (panorama)" width="900">

[Sample report (interactive: click a player row for the heat map)](https://cyuceturk-jpg.github.io/football-core/reports/sample_report.en.html)

Team colours: `--palette kit` (default: A white, B navy, green pitch) or `--palette contrast` (A blue, B red).

No face recognition, no player identification: players are tracks, told apart by position and kit colour only.

Footage: one panoramic match video from SoccerTrack v2 (Scott, Uchida, Kuroda, Kim, Fujii, 2025; https://huggingface.co/datasets/atomscott/soccertrack-v2), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: a 45-second excerpt, cropped to the pitch area, with detection, tracking and statistics overlays added. Only the video was used; the dataset's annotations and code were not used.

## Quick start

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models,dev]"
pytest                      # model-free tests, no weights or clips needed
```

Apple Silicon (MPS) and NVIDIA (CUDA) are used when available; otherwise CPU.

## Process a clip

```bash
futbol-bench path/to/clip.mp4 --preview     # detect, track, teams, ball -> runs/<clip>-<time>/
futbol-bench path/to/clip.mp4 --detector-size nano --max-seconds 30   # faster trial
futbol-bench path/to/clip.mp4 --weights my_finetune.pth               # your own weights
```

Defaults are in `configs/default.yaml`; `futbol-bench --help` lists every option (person threshold, tiling, tracker, switches for each stage). The run folder holds parquet tables plus `report.json`.

## Make a report

Pitch metres need a homography: a YAML file with 4+ image points matched to pitch coordinates, placed at `configs/homography/<clip>.yaml` (format: `src/futbol/radar.py`).

```bash
futbol-report <clip>                                    # runs/<run>/match_report.en.html + match_report.tr.html
futbol-report <clip> --lang en --measured measured.json # one language only; adds your own accuracy numbers
```

`measured.json` is optional: `{"ball_wrong": 2, "ball_total": 35, "ball_found": 30}`. Without it, the report says the ball accuracy was not measured.

Other tools: `futbol-radar`, `futbol-stats`, `futbol-passes`, `futbol-render` (overlay video). Fine-tuning: `notebooks/rfdetr_small_finetune_colab.ipynb` (bring your own COCO-format dataset).

## Supported camera types

| Camera | How pitch metres are found | Config files | Entry point |
|---|---|---|---|
| **Moving broadcast** (pan/tilt/zoom) | hand-set pitch points, carried frame by frame by camera-motion tracking (one homography per frame) | `configs/default.yaml` + `configs/homography/<clip>.yaml` | `futbol-bench`, `futbol-report` |
| **Fixed panorama** (one stitched wide image, camera does not move) | one cylindrical model (pan angle, focal length, row centre + a homography) fitted to hand-set points; no per-frame motion | `configs/panorama.yaml` + `configs/homography/panorama.yaml` (15 points) | `scripts/panorama_*.py` |

The panorama path (tiled detection on the pitch band, a pitch polygon that removes stands and bench, a tracker tuned for a fixed camera) runs in this order; every script has `--help` or a usage line at the top:

```bash
python scripts/panorama_run.py detect CLIP dets.npz --weights my_finetune.pth   # slow, once; detections are cached
python scripts/panorama_run.py run CLIP dets.npz                               # tracks, teams, ball -> runs/panorama
python scripts/panorama_homography.py CLIP configs/homography/panorama.yaml runs/panorama/homography_points.jpg
python scripts/panorama_radar.py runs/panorama                                 # pitch metres + stats tables
cp runs/panorama/player_stats.csv runs/panorama/player_stats_v1.csv            # panorama_stats.py reads this copy
python -m futbol.passes runs/panorama && python scripts/panorama_stats.py runs/panorama
python scripts/panorama_ball_check.py CLIP runs/panorama                       # 20-frame visual ball check
python scripts/panorama_report.py runs/panorama [--measured measured.json]     # HTML report
```

**Writing a config for a new camera**

1. *Broadcast:* copy `configs/homography/<example>.yaml`. Put 4+ points as `image: [x, y]` (pixels) and `pitch: [x, y]` (metres, 105 × 68, origin at one corner). Spread them over the whole pitch and keep them on frame `frame:` of the clip. Check with `scripts/homography_check.py`.
2. *Fixed panorama:* copy `configs/panorama.yaml` and `configs/homography/panorama.yaml`. In the points file set `image_size: [width, height]`, `model: cylindrical`, `pitch_length` / `pitch_width` and 12+ points, including the far half of the pitch (the cylinder needs both rows). `scripts/panorama_homography.py` prints the leave-one-out error in metres for each model; take the cylinder only if it beats `single_H`. In `configs/panorama.yaml` set `crop` (pitch band), `tile` (about the model input size), `pitch_polygon` (`scripts/panorama_polygon.py` suggests one) and, if you need it, `source_note` for the attribution box.
3. The pitch size is an assumption unless you measured it; distances and speeds scale with it.

## Known limits

- **Ball:** the hardest object. On our own 35 hand-labelled frames the pipeline ball was wrong in about 6% (2 of 35) and empty in 3 more; passes and possession have gaps where the ball is not seen. Measure on your footage.
- **Homography drift:** points are set by hand and carried by camera motion, so they drift. Distances, speeds and heat maps are approximate.
- **Track ≠ player:** when tracking breaks, the same player gets a new ID. Shirt numbers are not read.
- Team split uses shirt colour; far players, shadows and goalkeepers can be wrong. Pass detection is experimental.

## Licence

Apache-2.0 (`LICENSE`). Dependencies and their licences: `THIRD_PARTY.md`. No AGPL/GPL code is used. Weights and training data are not included; check the licence of your own data and weights.
