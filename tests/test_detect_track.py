"""In-pipeline test of the detection/tracking stages.

A fake detector with known positions is used instead of a real model, so that
we can test whether the tracker keeps IDs and the coordinate scaling.
"""

import numpy as np
import pytest

from futbol.detect import BALL, PERSON, DetectionStage, Detections, RFDETRDetector, to_detections
from futbol.io.sink import ParquetSink
from futbol.io.source import VideoFileSource
from futbol.pipeline import Pipeline
from futbol.synthetic import make_video
from futbol.track import TrackStage


class FakeDetector:
    """Two players move horizontally, one ball stands still (working resolution: 320x180)."""

    def __init__(self):
        self.i = 0

    def detect(self, image):
        h, w = image.shape[:2]
        assert (w, h) == (320, 180)
        x = 20 + self.i * 1.0
        self.i += 1
        xyxy = np.array([[x, 40, x + 12, 80], [x + 100, 90, x + 112, 130], [200, 150, 204, 154]],
                        np.float32)
        return Detections(xyxy, np.array([0.9, 0.85, 0.5], np.float32),
                          np.array([PERSON, PERSON, BALL]))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("v") / "clip.mp4", seconds=3.0, fps=25)


@pytest.mark.parametrize("kind", ["bytetrack", "botsort"])
def test_tracking_keeps_two_stable_ids(clip, tmp_path, kind):
    with VideoFileSource(clip, work_width=320, hwaccel=False) as src:
        scale = (src.info.width / src.info.work_width, src.info.height / src.info.work_height)
        stages = [DetectionStage(FakeDetector(), scale=scale),
                  TrackStage(src.info.fps, kind=kind, scale=scale)]
        sink = ParquetSink(tmp_path / "run")
        Pipeline(src, sink, frame_stages=stages, window_length_s=1.5, window_step_s=1.0).run()

    tracks = sink.read("tracks").to_pydict()
    ids = set(tracks["track_id"])
    assert len(ids) == 2, ids
    assert len(tracks["t"]) >= 2 * 70  # 75 frames, the first few frames are activation
    # coordinates must be converted to original pixels (640x360): scale 2
    assert max(tracks["x2"]) > 320

    det = sink.read("detections").to_pydict()
    assert det["cls"].count("ball") == 75
    i = det["cls"].index("ball")
    assert det["x1"][i] == pytest.approx(400.0)


def test_detection_every_n(clip, tmp_path):
    with VideoFileSource(clip, work_width=320, hwaccel=False) as src:
        stages = [DetectionStage(FakeDetector(), scale=(2.0, 2.0), every_n=5)]
        sink = ParquetSink(tmp_path / "run")
        Pipeline(src, sink, frame_stages=stages).run()
    frames = set(sink.read("detections").to_pydict()["frame"])
    assert frames == set(range(0, 75, 5))


def test_rfdetr_rejects_non_apache_sizes():
    with pytest.raises(ValueError):
        RFDETRDetector(size="xlarge")


@pytest.mark.slow
def test_rfdetr_maps_coco_ids_to_person():
    """Real model: catches an ID-mapping bug (class name 'person' -> PERSON)."""
    from pathlib import Path
    clips = sorted(Path("data/clips").glob("*.*"))
    clips = [c for c in clips if c.suffix.lower() in {".mp4", ".mov", ".mkv"}]
    if not clips or not Path("models/rf-detr-nano.pth").exists():
        pytest.skip("no real clip or model")
    det = RFDETRDetector(size="nano", compile=False, dtype="float32")
    with VideoFileSource(clips[0], work_width=1280, hwaccel=False, start_s=45, max_seconds=0.1) as src:
        frame = next(iter(src))
    d = det.detect(frame.image)
    assert (d.cls == PERSON).sum() >= 5


def test_role_classes_map_to_person_and_deduplicate():
    """Fine-tuned classes become person + role; if one person gets two roles the more confident one stays."""
    boxes = [[0, 0, 10, 30], [0, 0, 10, 30], [50, 0, 60, 30], [90, 90, 94, 94], [0, 0, 1, 1]]
    names = ["player", "referee", "goalkeeper", "ball", "football-players"]
    d = to_detections(boxes, [0.5, 0.8, 0.6, 0.4, 0.9], names, {PERSON: 0.3, BALL: 0.25})
    assert list(d.cls) == [PERSON, PERSON, BALL]
    assert list(d.role) == ["referee", "goalkeeper", ""]
    assert list(d.select(d.cls == BALL).role) == [""]


def test_coco_classes_have_no_role():
    d = to_detections([[0, 0, 10, 30], [0, 0, 10, 30]], [0.9, 0.8], ["person", "person"],
                      {PERSON: 0.3, BALL: 0.25})
    assert d.role is None and len(d) == 2          # no extra NMS for the COCO model


def test_checkpoint_resolution_falls_back_to_training_config(tmp_path):
    """If resolution is empty in train_info.json, it is read from training_config.json (nested section)."""
    import json

    from futbol.detect import _checkpoint_kwargs

    w = tmp_path / "checkpoint_best_total.pth"
    assert _checkpoint_kwargs(w) == {}
    (tmp_path / "train_info.json").write_text(json.dumps({"resolution": None}))
    assert _checkpoint_kwargs(w) == {}
    (tmp_path / "training_config.json").write_text(json.dumps({"model_config": {"resolution": 512}}))
    assert _checkpoint_kwargs(w) == {"resolution": 512}
    (tmp_path / "train_info.json").write_text(json.dumps({"resolution": 768}))
    assert _checkpoint_kwargs(w) == {"resolution": 768}
