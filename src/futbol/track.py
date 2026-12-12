"""Takip aşaması: oyuncu tespitlerinden tracklet'ler.

Lisans: `trackers` (Roboflow) Apache-2.0, `supervision` MIT.

- "botsort" (varsayılan): kamera hareketi telafisi (CMC) var. Dönen/zoom
  yapan antrenman kamerası ve yayın görüntüsü için uygun. İleride panorama
  kalibrasyonundan gelen kamera dönüşümü `cmc_transform` ile verilebilir.
- "bytetrack": daha hızlı, sabit kamerada yeterli.

Top bu aşamada takip edilmez; top seçimi ve yörüngesi Faz 1'de ayrı yazılacak.
Ayak noktası (kutunun alt ortası) sahaya izdüşüm için ayrıca yazılır.

Kare filtresi (frame_filter.py) bir kareyi atarsa takip o karede çalışmaz.
Atılan bölümden sonraki ilk geçerli karede takipçi sıfırlanır: kesmeden önceki
kutularla eşleştirme yapılmaz. `reset()` ID sayacını da sıfırladığı için ID'ler
kaydırılır; kesmenin iki yanındaki ID'ler hiçbir zaman çakışmaz.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.detect import PERSON
from futbol.io.source import Frame


def _track_roles(boxes: np.ndarray, p, min_iou: float = 0.3) -> list[str]:
    """İz kutusu başına rol: aynı karedeki en çok örtüşen kişi tespitinin rolü ("" = rol yok/eşleşmedi).

    Takipçi Kalman ile düzeltilmiş kutu verir; rol modelin o karedeki sınıfından alınır.
    """
    if p.role is None or not len(p) or not len(boxes):
        return [""] * len(boxes)
    from futbol.evaluate import iou_matrix

    m = iou_matrix(np.asarray(boxes, float), np.asarray(p.xyxy, float))
    best = m.argmax(1)
    return [str(p.role[j]) if m[i, j] >= min_iou else "" for i, j in enumerate(best)]


class TrackStage:
    name = "track"

    def __init__(self, fps: float, kind: str = "botsort", scale: tuple[float, float] = (1.0, 1.0),
                 lost_seconds: float = 1.5, high_conf: float = 0.35,
                 activation: float = 0.35) -> None:
        import supervision as sv
        import trackers

        self._sv = sv
        self.sx, self.sy = scale
        buf = max(1, int(round(lost_seconds * fps)))
        if kind == "botsort":
            self.tracker = trackers.BoTSORTTracker(lost_track_buffer=buf, frame_rate=fps,
                                                   track_activation_threshold=activation,
                                                   high_conf_det_threshold=high_conf)
        elif kind == "bytetrack":
            self.tracker = trackers.ByteTrackTracker(lost_track_buffer=buf, frame_rate=fps,
                                                     track_activation_threshold=activation,
                                                     high_conf_det_threshold=high_conf)
        else:
            raise ValueError("tracker: 'botsort' ya da 'bytetrack'")
        self.kind = kind
        self._paused = False   # son karede kare filtresi atma kararı verdi mi
        self._id_offset = 0
        self._next_id = 0      # şimdiye kadar verilen en büyük ID + 1
        self.resets = 0

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        det = ctx.state.get("detections")
        if not ctx.state.get("frame_ok", True):
            self._paused = True
            ctx.state["tracks"] = []
            return {}
        if det is None:  # bu karede tespit yapılmadı (every_n > 1)
            return {}
        if self._paused:
            self.tracker.reset()
            self._id_offset = self._next_id
            self._paused = False
            self.resets += 1
        p = det.select(det.cls == PERSON)
        on_pitch = ctx.state.get("on_pitch")
        if on_pitch is not None:
            # Saha dışı kişiler (kulübe, görevli, seyirci; pitch.py) takibe girmez.
            p = p.select(on_pitch)
        # Takipçi çalışma çözünürlüğündeki kareyle (CMC için) aynı koordinatta çalışmalı.
        inv = np.array([self.sx, self.sy, self.sx, self.sy], np.float32)
        svd = self._sv.Detections(xyxy=p.xyxy / inv, confidence=p.conf,
                                  class_id=np.zeros(len(p), int))
        if self.kind == "botsort":
            out = self.tracker.update(svd, frame=frame.image, timestamp=frame.t)
        else:
            out = self.tracker.update(svd, timestamp=frame.t)

        rows = []
        if out.tracker_id is None:
            return {}
        boxes = out.xyxy * inv
        roles = _track_roles(boxes, p)
        for b, tid, s, role in zip(boxes, out.tracker_id, out.confidence, roles):
            if tid is None or tid < 0:
                continue
            tid = int(tid) + self._id_offset
            self._next_id = max(self._next_id, tid + 1)
            rows.append({
                "t": frame.t, "frame": frame.index, "track_id": tid, "conf": float(s),
                "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
                "foot_x": float((b[0] + b[2]) / 2), "foot_y": float(b[3]), "role": role,
            })
        ctx.state["tracks"] = rows
        return {"tracks": rows}
