"""render.py: tablo imleci pencere parçalarını sırayla yükler ve geçmişi bırakır."""
import pyarrow as pa
import pyarrow.parquet as pq

from futbol.render import _TableCursor


def test_table_cursor_streams_parts(tmp_path):
    d = tmp_path / "ball"
    d.mkdir()
    # İki pencere parçası: 0-9 ve 10-19 (kare 5 ve 15'te satır yok).
    for k, frames in enumerate([range(0, 10), range(10, 20)]):
        rows = [{"t": f / 25, "frame": f, "x": float(f)} for f in frames if f not in (5, 15)]
        pq.write_table(pa.Table.from_pylist(rows), d / f"part-{k:05d}.parquet")
    c = _TableCursor(tmp_path, "ball")
    assert c.get(0)[0]["x"] == 0.0
    assert len(c.parts) == 1                 # ikinci parça henüz yüklenmedi
    assert c.get(5) == []
    assert c.get(12)[0]["x"] == 12.0
    assert min(c.by_frame) == 12             # geçmiş kareler bırakıldı
    assert c.get(15) == [] and c.get(19)[0]["frame"] == 19
    assert c.get(30) == []
