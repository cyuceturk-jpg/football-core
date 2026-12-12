"""Akış hattı: kaynak -> kare aşamaları -> kayan pencere -> pencere aşamaları -> disk.

Şema (docs/03):

    FrameSource ──kare──> [RingBuffer] ──> FrameStage'ler (tespit, takip, ...)
                                              │ kare başına kayıtlar
                                              v
                                       SlidingWindower (30 sn / 25 sn adım)
                                              │ Window
                                              v
                              WindowStage'ler (yumuşatma, olaylar, ID eşleştirme)
                                              │ tablolar (yalnız sahiplik aralığı)
                                              v
                                        ParquetSink  +  taşınan durum (state)

Faz 0'da aşamalar boş ya da basit; modeller (tespit, takip, kalibrasyon)
bu iki arayüze uyan sınıflar olarak eklenecek. Her aşamanın süresi ayrı
ölçülür, Faz 0 raporunun ana girdisi bu.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

from futbol.io.sink import ParquetSink
from futbol.io.source import Frame, FrameSource
from futbol.stream.ring_buffer import RingBuffer
from futbol.stream.window import SlidingWindower, Window


@dataclass
class Context:
    """Aşamaların paylaştığı bağlam."""
    ring: RingBuffer
    state: dict[str, Any] = field(default_factory=dict)  # pencereler arası taşınan küçük durum


class FrameStage(Protocol):
    name: str

    def process(self, frame: Frame, ctx: Context) -> dict[str, list[dict[str, Any]]]:
        """Bir kareyi işler; {tablo_adı: [satır, ...]} döndürür. Her satırda 't' olmalı."""
        ...


class WindowStage(Protocol):
    name: str

    def process(self, window: "TableWindow", ctx: Context) -> dict[str, list[dict[str, Any]]]:
        """Bir pencereyi işler; {tablo_adı: [satır, ...]} döndürür. Her satırda 't' olmalı."""
        ...


@dataclass
class TableWindow:
    """Bir penceredeki kayıtlar, tabloya göre gruplanmış."""
    window: Window
    tables: dict[str, list[dict[str, Any]]]


class FrameIndexStage:
    """En basit aşama: her kare için zaman damgası satırı yazar.

    Hattın uçtan uca doğru çalıştığını ve hiçbir karenin kaybolmadığını ya da
    çift yazılmadığını doğrulamak için kullanılır.
    """
    name = "frame_index"

    def process(self, frame: Frame, ctx: Context) -> dict[str, list[dict[str, Any]]]:
        return {"frames": [{"t": frame.t, "frame": frame.index}]}


@dataclass
class RunStats:
    frames: int = 0
    windows: int = 0
    wall_s: float = 0.0
    video_s: float = 0.0
    stage_s: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    peak_rss_mb: float = 0.0
    ring_capacity: int = 0
    ring_peak_mb: float = 0.0

    @property
    def fps(self) -> float:
        return self.frames / self.wall_s if self.wall_s else 0.0

    @property
    def realtime_factor(self) -> float:
        """>1 ise gerçek zamandan hızlı."""
        return self.video_s / self.wall_s if self.wall_s else 0.0


class Pipeline:
    def __init__(
        self,
        source: FrameSource,
        sink: ParquetSink,
        frame_stages: list[FrameStage] | None = None,
        window_stages: list[WindowStage] | None = None,
        window_length_s: float = 30.0,
        window_step_s: float = 25.0,
        ring_seconds: float = 3.0,
        ring_budget_mb: float | None = 1500.0,
    ) -> None:
        self.source = source
        self.sink = sink
        self.frame_stages = frame_stages if frame_stages is not None else [FrameIndexStage()]
        self.window_stages = window_stages or []
        self.window_length_s = window_length_s
        self.window_step_s = window_step_s
        info = source.info
        self.ctx = Context(ring=RingBuffer(
            ring_seconds, info.fps, info.work_width * info.work_height * 3, ring_budget_mb,
        ))
        self.stats = RunStats(ring_capacity=self.ctx.ring.capacity)

    def _emit(self, window: Window) -> None:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in window.records:
            grouped[rec["_table"]].append({k: v for k, v in rec.items() if k != "_table"})
        tw = TableWindow(window=window, tables=dict(grouped))

        outputs: dict[str, list[dict[str, Any]]] = dict(tw.tables)
        for stage in self.window_stages:
            t0 = time.perf_counter()
            for table, rows in stage.process(tw, self.ctx).items():
                outputs[table] = rows  # aşama aynı adlı tabloyu (ör. yumuşatılmış) değiştirebilir
            self.stats.stage_s[stage.name] += time.perf_counter() - t0

        t0 = time.perf_counter()
        for table, rows in outputs.items():
            self.sink.write(table, window.index, [r for r in rows if window.owns(r["t"])])
        self.stats.stage_s["sink"] += time.perf_counter() - t0
        self.stats.windows += 1

    def run(self) -> RunStats:
        import psutil

        proc = psutil.Process()
        windower: SlidingWindower | None = None
        start = time.perf_counter()
        first_t = last_t = None

        it = iter(self.source)
        while True:
            t0 = time.perf_counter()
            frame = next(it, None)
            self.stats.stage_s["decode"] += time.perf_counter() - t0
            if frame is None:
                break

            if windower is None:
                first_t = frame.t
                windower = SlidingWindower(self.window_length_s, self.window_step_s, t0=frame.t)
            last_t = frame.t

            self.ctx.ring.push(frame)
            for stage in self.frame_stages:
                t0 = time.perf_counter()
                result = stage.process(frame, self.ctx)
                self.stats.stage_s[stage.name] += time.perf_counter() - t0
                for table, rows in result.items():
                    for row in rows:
                        for window in windower.push({**row, "_table": table}):
                            self._emit(window)

            self.stats.frames += 1
            if self.stats.frames % 50 == 0:
                self.stats.peak_rss_mb = max(self.stats.peak_rss_mb, proc.memory_info().rss / 2**20)
                self.stats.ring_peak_mb = max(self.stats.ring_peak_mb, self.ctx.ring.nbytes / 2**20)

        if windower is not None:
            for window in windower.flush():
                self._emit(window)

        for stage in self.frame_stages:
            close = getattr(stage, "close", None)
            if close:
                close()

        self.stats.wall_s = time.perf_counter() - start
        if first_t is not None:
            fps = self.source.info.fps
            self.stats.video_s = (last_t - first_t) + 1.0 / fps
        self.stats.peak_rss_mb = max(self.stats.peak_rss_mb, proc.memory_info().rss / 2**20)
        self.stats.ring_peak_mb = max(self.stats.ring_peak_mb, self.ctx.ring.nbytes / 2**20)
        return self.stats
