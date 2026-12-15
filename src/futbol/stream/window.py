"""Overlapping sliding window for numeric data.

Window k covers the range [k*step, k*step + length). The overlap (default
5 s) gives context so that events at the boundary are not cut and for ID matching.

Rule against double counting: each window has an "ownership range",
[k*step, (k+1)*step). A window sees all the data but writes to disk only the rows in its own
ownership range. The last window owns everything that remains.
So every timestamp is written by exactly one window.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class Window:
    index: int
    start: float          # range it covers [start, end)
    end: float
    commit_start: float   # ownership range [commit_start, commit_end)
    commit_end: float
    records: list[dict[str, Any]] = field(default_factory=list)

    def owns(self, t: float) -> bool:
        return self.commit_start <= t < self.commit_end


class SlidingWindower:
    """Takes records (dicts that each carry a 't' field) and yields the windows that fill up."""

    def __init__(self, length_s: float, step_s: float, t0: float = 0.0) -> None:
        if not 0 < step_s <= length_s:
            raise ValueError("0 < step_s <= length_s is required")
        self.length = length_s
        self.step = step_s
        self.t0 = t0
        self._k = 0
        self._buf: deque[dict[str, Any]] = deque()

    def _make(self, k: int, last: bool) -> Window:
        start = self.t0 + k * self.step
        return Window(
            index=k,
            start=start,
            end=start + self.length,
            commit_start=-math.inf if k == 0 else start,
            commit_end=math.inf if last else start + self.step,
            records=[r for r in self._buf if r["t"] < start + self.length],
        )

    def push(self, record: dict[str, Any]) -> Iterator[Window]:
        """Add the record; yields the window(s) completed by it."""
        t = record["t"]
        while t >= self.t0 + self._k * self.step + self.length:
            yield self._make(self._k, last=False)
            self._k += 1
            next_start = self.t0 + self._k * self.step
            while self._buf and self._buf[0]["t"] < next_start:
                self._buf.popleft()
        self._buf.append(record)

    def flush(self) -> Iterator[Window]:
        """At the end of the stream, yield the last window (owner of everything that remains)."""
        if self._buf:
            yield self._make(self._k, last=True)
            self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)
