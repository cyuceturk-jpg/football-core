"""Sayısal veri için örtüşen kayan pencere (docs/03).

Pencere k, [k*adım, k*adım + uzunluk) aralığını kapsar. Örtüşme (varsayılan
5 sn) sınırdaki olayların kesilmemesi ve ID eşleştirme için bağlam sağlar.

Çift sayımı önleme kuralı: her pencerenin bir "sahiplik aralığı" vardır,
[k*adım, (k+1)*adım). Pencere bütün veriyi görür ama diske yalnızca kendi
sahiplik aralığındaki satırları yazar. Son pencere kalan her şeyin sahibidir.
Böylece her zaman damgası tam olarak bir pencere tarafından yazılır.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class Window:
    index: int
    start: float          # kapsadığı aralık [start, end)
    end: float
    commit_start: float   # sahiplik aralığı [commit_start, commit_end)
    commit_end: float
    records: list[dict[str, Any]] = field(default_factory=list)

    def owns(self, t: float) -> bool:
        return self.commit_start <= t < self.commit_end


class SlidingWindower:
    """Kayıtları (her biri 't' alanı taşıyan dict) alır, dolan pencereleri verir."""

    def __init__(self, length_s: float, step_s: float, t0: float = 0.0) -> None:
        if not 0 < step_s <= length_s:
            raise ValueError("0 < step_s <= length_s olmalı")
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
        """Kaydı ekler; bu kayıtla tamamlanan pencere(ler)i üretir."""
        t = record["t"]
        while t >= self.t0 + self._k * self.step + self.length:
            yield self._make(self._k, last=False)
            self._k += 1
            next_start = self.t0 + self._k * self.step
            while self._buf and self._buf[0]["t"] < next_start:
                self._buf.popleft()
        self._buf.append(record)

    def flush(self) -> Iterator[Window]:
        """Akış bitince son pencereyi (kalan her şeyin sahibi) üretir."""
        if self._buf:
            yield self._make(self._k, last=True)
            self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)
