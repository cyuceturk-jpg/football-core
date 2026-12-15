"""scripts/make_finetune_split.py: videos from the same match as the test clip must not enter the training copy."""
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "make_finetune_split", Path(__file__).resolve().parents[1] / "scripts" / "make_finetune_split.py")
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


def _dataset(root: Path) -> Path:
    d = root / "ds" / "train"
    d.mkdir(parents=True)
    names = ["2e57b9_1_1_png.rf.a.jpg", "08fd33_1_1_png.rf.b.jpg"]
    for n in names:
        (d / n).write_bytes(n.encode())
    (d / "_annotations.coco.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "ball"}],
        "images": [{"id": i, "file_name": n} for i, n in enumerate(names)],
        "annotations": [{"id": i, "image_id": i, "category_id": 1} for i in range(2)]}))
    return d.parent


def test_excluded_video_is_removed_and_source_untouched(tmp_path):
    ds = _dataset(tmp_path)
    s = ms.make_split(ds, {"2e57b9"}, tmp_path / "out")
    coco = json.loads((tmp_path / "out" / "train" / "_annotations.coco.json").read_text())
    assert [im["file_name"] for im in coco["images"]] == ["08fd33_1_1_png.rf.b.jpg"]
    assert [a["image_id"] for a in coco["annotations"]] == [1]
    assert s["train"]["removed"] == ["2e57b9_1_1_png.rf.a.jpg"]
    assert not (tmp_path / "out" / "train" / "2e57b9_1_1_png.rf.a.jpg").exists()
    assert (ds / "train" / "2e57b9_1_1_png.rf.a.jpg").exists()


def test_unknown_video_id_fails(tmp_path):
    with pytest.raises(SystemExit):
        ms.make_split(_dataset(tmp_path), {"yok123"}, tmp_path / "out")
