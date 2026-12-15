"""Writing results to disk (write when each window finishes, then forget).

Each table is written to its own folder as one Parquet part per window:

    runs/<run>/tracks/part-00000.parquet
    runs/<run>/tracks/part-00001.parquet
    runs/<run>/events/part-00000.parquet

Why part by part: if the process is interrupted, the windows already written are not lost, and the
table of the whole match is never accumulated in memory. Afterwards DuckDB or pyarrow can read
`runs/<run>/tracks/*.parquet` as one table.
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
        """Read all parts of a table (for analysis/tests)."""
        return pq.read_table(self.run_dir / table_name)


def read_run_table(run_dir: str | Path, table: str, raw: bool = False) -> dict[str, list] | None:
    """Read a run's table (all window parts together) as a dictionary of columns.

    Returns None if the table was never written. Tools that run afterwards (radar, stats,
    passes) use this; during streaming the whole table is not read. Unless `raw`, the manual corrections of the
    config (merge_tracks, team_overrides; futbol.overrides) are applied.
    """
    files = sorted(Path(run_dir, table).glob("*.parquet"))
    d = pq.read_table([str(f) for f in files]).to_pydict() if files else None
    if d is None or raw:
        return d
    from futbol.overrides import transform

    return transform(run_dir, table, d)
