# futbol-core

[Türkçe](README.tr.md)

Single-camera football analytics. It reads a match or training video and writes per-frame tables (players, ball, teams), a pitch radar, heat maps, passes and a one-page HTML report. Video is processed as a stream, so memory stays flat on long clips.

Pipeline: RF-DETR detection → BoT-SORT tracking → camera motion → team split by shirt colour → ball stage → hand-set homography to pitch metres → stats.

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
futbol-report <clip> --lang en                          # runs/<run>/match_report.html
futbol-report <clip> --lang en --measured measured.json # adds your own accuracy numbers
```

`measured.json` is optional: `{"ball_wrong": 2, "ball_total": 35, "ball_found": 30}`. Without it, the report says the ball accuracy was not measured.

Other tools: `futbol-radar`, `futbol-stats`, `futbol-passes`, `futbol-render` (overlay video). Fine-tuning: `notebooks/rfdetr_small_finetune_colab.ipynb` (bring your own COCO-format dataset).

## Known limits

- **Ball:** the hardest object. On our own 35 hand-labelled frames the pipeline ball was wrong in about 6% (2 of 35) and empty in 3 more; passes and possession have gaps where the ball is not seen. Measure on your footage.
- **Homography drift:** points are set by hand and carried by camera motion, so they drift. Distances, speeds and heat maps are approximate.
- **Track ≠ player:** when tracking breaks, the same player gets a new ID. Shirt numbers are not read.
- Team split uses shirt colour; far players, shadows and goalkeepers can be wrong. Pass detection is experimental.

## Licence

Apache-2.0 (`LICENSE`). Dependencies and their licences: `THIRD_PARTY.md`. No AGPL/GPL code is used. Weights and training data are not included; check the licence of your own data and weights.
