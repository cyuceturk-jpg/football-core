"""Sonuçları diske yazma (docs/03: her pencere bitince yaz, sonra unut).

Her tablo kendi klasörüne pencere başına bir Parquet parçası olarak yazılır:

    runs/<koşu>/tracks/part-00000.parquet
    runs/<koşu>/tracks/part-00001.parquet
    runs/<koşu>/events/part-00000.parquet

Neden parça parça: işlem yarıda kesilirse yazılmış pencereler kaybolmaz ve
hafızada hiçbir zaman tüm maçın tablosu birikmez. Sonradan DuckDB ya da
pyarrow ile `runs/<koşu>/tracks/*.parquet` tek tablo gibi okunur.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


class ParquetSink:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.rows_written: dict[str, int] = {}

    def write(self, table_name: str, window_index: int, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        out_dir = self.run_dir / table_name
        out_dir.mkdir(exist_ok=True)
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, out_dir / f"part-{window_index:05d}.parquet")
        self.rows_written[table_name] = self.rows_written.get(table_name, 0) + len(rows)

    def read(self, table_name: str) -> pa.Table:
        """Bir tablonun tüm parçalarını okur (analiz/test için)."""
        return pq.read_table(self.run_dir / table_name)


def read_run_table(run_dir: str | Path, table: str) -> dict[str, list] | None:
    """Bir koşunun tablosunu (tüm pencere parçaları birlikte) sütun sözlüğü olarak okur.

    Tablo hiç yazılmamışsa None döner. Sonradan çalışan araçlar (radar, stats,
    passes) bunu kullanır; akış sırasında tüm tablo okunmaz.
    """
    files = sorted(Path(run_dir, table).glob("*.parquet"))
    return pq.read_table([str(f) for f in files]).to_pydict() if files else None
