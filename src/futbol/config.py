"""Yapılandırma: configs/*.yaml dosyasını tipli nesnelere çevirir."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class SourceConfig:
    hwaccel: bool = False
    work_width: int | None = 1280


@dataclass
class RingBufferConfig:
    seconds: float = 3.0
    memory_budget_mb: float = 1500.0


@dataclass
class WindowConfig:
    length_s: float = 30.0
    step_s: float = 25.0

    def __post_init__(self) -> None:
        if not 0 < self.step_s <= self.length_s:
            raise ValueError("Pencere adımı 0'dan büyük ve pencere uzunluğundan küçük/eşit olmalı.")


@dataclass
class DetectorConfig:
    enabled: bool = True
    backend: str = "rfdetr"
    size: str = "small"           # nano | small | medium | large (Apache-2.0)
    compile: bool = True
    dtype: str = "float16"
    person_threshold: float = 0.3   # 11.12.2026 proje kararı (docs/09)
    ball_threshold: float = 0.25
    every_n: int = 1              # her n karede bir tespit
    models_dir: str = "models"
    weights: str | None = None    # fine-tune ağırlığı (.pth); boşsa COCO ağırlığı (yalnız Ar-Ge, docs/10)
    # Döşeme (tiling): görüntünün bir bandı (ör. üst yarı, uzak kenar) parçalara bölünüp
    # ayrıca modele verilir; küçük/uzak oyuncular modele daha büyük gider. docs/09.
    tile_rows: list[float] | None = None   # [üst, alt] kare yüksekliğinin oranı, ör. [0.0, 0.5]
    tile_cols: int = 3
    tile_overlap: float = 0.2     # komşu parçaların örtüşme oranı (kenarda kesilen oyuncu için)
    tile_every_n: int = 1         # parçalar her n karede bir (arada yalnız tüm kare); hız için
    tile_auto_band: bool = False  # bant çimin üst kenarından başlar (yükseklik = tile_rows farkı)


@dataclass
class FrameFilterConfig:
    """Oyun görüntüsü olmayan kareleri ele (bkz. frame_filter.py, docs/06)."""
    enabled: bool = True
    green_min: float = 0.45       # çim yeşili oranı alt sınırı
    height_max: float = 0.20      # medyan kişi kutusu boyu / kare yüksekliği üst sınırı
    person_min: int = 8           # kişi sayısı alt sınırı
    min_passed: int = 3           # geçmesi gereken kontrol sayısı (3 = hepsi)


@dataclass
class PitchConfig:
    """Saha dışı eleme: yeşil saha maskesi + yakın yan çizgi (pitch.py)."""
    enabled: bool = True
    line_margin: float = 0.6      # yan çizginin bu kadar (x kutu boyu) altı saha dışı; yan hakem içeride
    touchline: bool = True        # False: yalnız yeşil maske


@dataclass
class TrackerConfig:
    enabled: bool = True
    kind: str = "botsort"         # botsort (kamera hareketi telafisi) | bytetrack
    lost_seconds: float = 1.5
    high_conf: float = 0.35       # bunun altı yalnız var olan izi sürdürür (ByteTrack 2. eşleştirme)
    activation: float = 0.35      # yeni iz açmak için en az güven (0,5'te uzak çizgideki oyuncu
    #                               ve kaleciler iz alamıyordu; ölçüm docs/09)


@dataclass
class TeamConfig:
    """Forma rengiyle takım A / B / diğer (team.py)."""
    enabled: bool = True
    k: int = 4                    # ilk kümeleme sayısı; yakın kümeler birleştirilir
    merge_dist: float = 20.0      # bu uzaklıktan yakın kümeler aynı takım (Lab, L x 0,5)
    other_dist: float = 22.0      # en yakın takım merkezine bundan uzak renk "diğer"
    other_clusters: bool = True   # takım dışı kümeye (hakem/kaleci) daha yakın renk de "diğer"


@dataclass
class BallConfig:
    """Top seçimi, sahip ve sahiplik boşluğu doldurma (ball.py)."""
    enabled: bool = True
    max_gap_s: float = 2.5        # daha uzun boşluk doldurulmaz; pencere örtüşmesinden küçük olmalı
    near_ratio: float = 1.0       # top-ayak mesafesi <= near_ratio x oyuncu boyu ise "yanında"
    flag_static: bool = True      # hiç hareket etmemiş adayı (penaltı noktası) şüpheli işaretle
    static_px: float = 12.0       # 1080p'de; ufuk içinde bu kadar yer değiştiren aday "hareketli"
    unflag_near: float | None = 0.5  # sabit aday oyuncunun ayağındaysa (<= bu x boy) şüpheli sayma; None: kapalı
    hysteresis: bool = False      # zayıf adayı güvenilir topa yakınsa kabul et (ball.py, docs/13)
    weak_threshold: float = 0.08  # histerezis için dedektör top eşiği (zayıf adayların alt sınırı)
    hyst_s: float = 0.5
    hyst_px: float = 30.0         # 1080p'de, güvenilir toptan izin verilen taban uzaklık
    hyst_speed_px: float = 25.0   # kare aralığı başına eklenen uzaklık
    hyst_max_run: int = 10        # üst üste en çok bu kadar zayıf kare


@dataclass
class OutputConfig:
    dir: str = "runs"


@dataclass
class Config:
    source: SourceConfig = field(default_factory=SourceConfig)
    ring_buffer: RingBufferConfig = field(default_factory=RingBufferConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    frame_filter: FrameFilterConfig = field(default_factory=FrameFilterConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    team: TeamConfig = field(default_factory=TeamConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        kwargs = {}
        for f in fields(cls):
            section_cls = f.default_factory  # type: ignore[misc]
            kwargs[f.name] = section_cls(**raw.get(f.name, {}))
        return cls(**kwargs)
