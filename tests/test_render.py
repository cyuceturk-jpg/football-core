"""render.py: the table cursor loads window parts in order and drops the past."""
import pyarrow as pa
import pyarrow.parquet as pq

from futbol.render import _TableCursor


def test_table_cursor_streams_parts(tmp_path):
    d = tmp_path / "ball"
    d.mkdir()
    # Two window parts: 0-9 and 10-19 (no row at frames 5 and 15).
    for k, frames in enumerate([range(0, 10), range(10, 20)]):
        rows = [{"t": f / 25, "frame": f, "x": float(f)} for f in frames if f not in (5, 15)]
        pq.write_table(pa.Table.from_pylist(rows), d / f"part-{k:05d}.parquet")
    c = _TableCursor(tmp_path, "ball")
    assert c.get(0)[0]["x"] == 0.0
    assert len(c.parts) == 1                 # the second part is not loaded yet
    assert c.get(5) == []
    assert c.get(12)[0]["x"] == 12.0
    assert min(c.by_frame) == 12             # past frames dropped
    assert c.get(15) == [] and c.get(19)[0]["frame"] == 19
    assert c.get(30) == []
