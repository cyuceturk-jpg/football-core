"""Shared helpers: run table reader and the grass-green mask."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from futbol.frame_filter import grass_mask, green_ratio
from futbol.io.sink import ParquetSink, read_run_table


def test_read_run_table_joins_parts_and_missing_is_none(tmp_path):
    sink = ParquetSink(tmp_path)
    sink.write("tracks", 0, [{"frame": 0, "track_id": 1}])
    sink.write("tracks", 1, [{"frame": 5, "track_id": 2}])
    d = read_run_table(tmp_path, "tracks")
    assert d == {"frame": [0, 5], "track_id": [1, 2]}
    assert read_run_table(tmp_path, "missing") is None


def test_grass_mask_matches_green_ratio():
    import cv2

    img = np.zeros((90, 160, 3), np.uint8)
    img[:, :80] = (40, 140, 50)      # grass green
    img[:, 80:] = (230, 230, 230)    # white shirt
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = grass_mask(hsv)
    assert m[:, :80].all() and not m[:, 80:].any()
    assert abs(green_ratio(img) - 0.5) < 0.02
