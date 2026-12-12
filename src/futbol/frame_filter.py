"""Kare filtresi: oyun görüntüsü olmayan kareleri istatistikten çıkarır.

Yayında tribün, yakın çekim (oyuncu, yedek kulübesi), tekrar gösterimi ya da
ekrana gelen başka bir pencere gibi kareler vardır. Bunlar koşu, pas ve takip
istatistiğini bozar. Her kare için üç ucuz kontrol yapılır:

  1. yeşil oran   : karenin ne kadarı çim yeşili (HSV ton aralığı)  >= green_min
  2. oyuncu boyu  : kişi kutularının medyan yüksekliği / kare yüksekliği <= height_max
  3. kişi sayısı  : >= person_min

Kare en az `min_passed` kontrolü geçerse "geçerli" sayılır. Varsayılan 3 (hepsi):
ölçümde 1 ("üçü de kalırsa at") yedek kulübesi yakın çekimini kaçırdı ve
kararı 44 kez açıp kapadı (bkz. docs/06, "Kare filtresi").

Atılan karelerde takip çalışmaz; atılan bir bölümden sonraki ilk geçerli
karede takip sıfırlanır (track.py). Eşikler docs/06'da ölçüldü.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.detect import PERSON
from futbol.io.source import Frame

CHECKS = ("green", "height", "persons")

# OpenCV HSV: ton 0-180. Çim ~35-80; geniş tutuldu (gölge, sarımsı çim, yapay çim).
_HUE_LO, _HUE_HI, _SAT_MIN, _VAL_MIN = 30, 90, 40, 40


def grass_mask(hsv: np.ndarray) -> np.ndarray:
    """OpenCV HSV dizisinde (son eksen H,S,V) çim yeşili piksellerin boolean maskesi.

    Kare filtresi, saha maskesi (pitch.py) ve forma rengi (team.py) aynı eşiği kullanır.
    """
    return ((hsv[..., 0] >= _HUE_LO) & (hsv[..., 0] <= _HUE_HI) & (hsv[..., 1] >= _SAT_MIN)
            & (hsv[..., 2] >= _VAL_MIN))


def green_ratio(image: np.ndarray, size: tuple[int, int] = (160, 90)) -> float:
    """RGB karede çim yeşili piksellerin oranı (küçültülmüş karede, ~0,2 ms)."""
    import cv2

    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return float(grass_mask(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)).mean())


def evaluate(green: float, heights: np.ndarray, *, green_min: float, height_max: float,
             person_min: int, min_passed: int) -> tuple[bool, list[str], float]:
    """Üç kontrolü uygular. (geçerli mi, kalan kontroller, medyan boy) döndürür.

    `heights` kişi kutusu yükseklikleri / kare yüksekliği. Kişi yoksa boy
    kontrolü de kalır (yakın çekimde model çoğu zaman kimseyi bulamaz).
    """
    med_h = float(np.median(heights)) if len(heights) else 0.0
    passed = {
        "green": green >= green_min,
        "height": len(heights) > 0 and med_h <= height_max,
        "persons": len(heights) >= person_min,
    }
    failed = [c for c in CHECKS if not passed[c]]
    return len(CHECKS) - len(failed) >= min_passed, failed, med_h


class FrameFilterStage:
    """Tespitten sonra, takipten önce çalışır. `ctx.state['frame_ok']` yazar."""
    name = "frame_filter"

    def __init__(self, fps: float, frame_height: int, green_min: float = 0.45,
                 height_max: float = 0.20, person_min: int = 8, min_passed: int = 3) -> None:
        if not 1 <= min_passed <= len(CHECKS):
            raise ValueError("min_passed 1 ile 3 arasında olmalı")
        self.fps = fps
        self.frame_height = frame_height  # orijinal piksel (tespit koordinatlarıyla aynı)
        self.params = dict(green_min=green_min, height_max=height_max,
                           person_min=person_min, min_passed=min_passed)
        self._ok: bool | None = None      # önceki karenin kararı (None: henüz kare yok)
        self.segment = -1                 # geçerli bölüm sayacı; her yeni geçerli bölümde artar
        self.frames = 0
        self.dropped = 0
        self.fail_counts = {c: 0 for c in CHECKS}
        self.dropped_ranges: list[list[float]] = []  # [başlangıç sn, bitiş sn]

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        det = ctx.state.get("detections")
        self.frames += 1
        if det is None:
            # Bu karede tespit yok (every_n > 1): önceki kararı koru.
            ok = self._ok is not False
            ctx.state["frame_ok"] = ok
            if not ok:
                self._count_drop(frame, [])
            return {}

        green = green_ratio(frame.image)
        boxes = det.xyxy[det.cls == PERSON]
        heights = (boxes[:, 3] - boxes[:, 1]) / self.frame_height
        ok, failed, med_h = evaluate(green, heights, **self.params)

        if ok and self._ok is not True:
            self.segment += 1
        self._ok = ok
        ctx.state["frame_ok"] = ok
        ctx.state["frame_failed"] = failed
        if not ok:
            self._count_drop(frame, failed)

        return {"frame_quality": [{
            "t": frame.t, "frame": frame.index, "ok": ok, "segment": self.segment if ok else -1,
            "green": round(green, 4), "persons": int(len(heights)), "height": round(med_h, 4),
            "failed": ",".join(failed),
        }]}

    def _count_drop(self, frame: Frame, failed: list[str]) -> None:
        self.dropped += 1
        for c in failed:
            self.fail_counts[c] += 1
        end = frame.t + 1.0 / self.fps
        if self.dropped_ranges and abs(self.dropped_ranges[-1][1] - frame.t) < 0.5 / self.fps:
            self.dropped_ranges[-1][1] = end
        else:
            self.dropped_ranges.append([frame.t, end])

    def summary(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "frames": self.frames,
            "dropped_frames": self.dropped,
            "dropped_s": round(self.dropped / self.fps, 2),
            "dropped_ratio": round(self.dropped / self.frames, 4) if self.frames else 0.0,
            "fail_counts": self.fail_counts,
            "dropped_ranges_s": [[round(a, 2), round(b, 2)] for a, b in self.dropped_ranges],
            "valid_segments": self.segment + 1,
        }
