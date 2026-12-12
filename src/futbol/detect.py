"""Tespit aşaması: oyuncu (person) ve top (sports ball).

Lisans: RF-DETR kodu ve Nano/Small/Medium/Large ağırlıkları Apache-2.0
(docs/05-lisanslar.md). XLarge/2XLarge modelleri ayrı lisanslı `rfdetr_plus`
paketindedir ve KULLANILMAZ.

Faz 0'da COCO ile eğitilmiş hazır ağırlıklar kullanılıyor; futbola özel
fine-tune (oyuncu/kaleci/hakem/antrenör/top/huni) Faz 1'de.

Koordinatlar her zaman ORİJİNAL video pikseline çevrilerek yazılır; böylece
çalışma çözünürlüğü değişse de sonraki aşamalar (kalibrasyon) etkilenmez.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from futbol.io.source import Frame

PERSON = "person"
BALL = "ball"
# Model sınıf adı -> (bizim sınıf, rol). COCO modeli rol bilmez; fine-tune modeli (docs/10) bilir.
ROLES = ("player", "goalkeeper", "referee")
_CLASS_MAP = {"person": (PERSON, ""), "sports ball": (BALL, ""), "ball": (BALL, ""),
              **{r: (PERSON, r) for r in ROLES}}


@dataclass
class Detections:
    """Bir karedeki tespitler (orijinal piksel koordinatı)."""
    xyxy: np.ndarray        # (N, 4) float32
    conf: np.ndarray        # (N,)
    cls: np.ndarray         # (N,) str: "person" / "ball"
    role: np.ndarray | None = None   # (N,) str: "player"/"goalkeeper"/"referee"/""; COCO modelinde None

    def __len__(self) -> int:
        return len(self.conf)

    def select(self, mask: np.ndarray) -> "Detections":
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask],
                          None if self.role is None else self.role[mask])


class Detector(Protocol):
    """Model arka ucu arayüzü: ileride Core ML / ONNX / TensorRT de buna uyacak."""

    def detect(self, image: np.ndarray) -> Detections: ...


class RFDETRDetector:
    SIZES = ("nano", "small", "medium", "large")  # yalnız Apache-2.0 olanlar

    def __init__(self, size: str = "small", device: str | None = None, compile: bool = True,
                 dtype: str = "float16", models_dir: str | Path = "models",
                 person_threshold: float = 0.3, ball_threshold: float = 0.25,
                 weights: str | Path | None = None) -> None:
        if size not in self.SIZES:
            raise ValueError(f"RF-DETR boyutu {self.SIZES} içinden olmalı (lisans nedeniyle).")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import rfdetr

        from futbol.device import select_device

        self.device = device or select_device()
        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall,
               "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[size]
        if weights is None:
            Path(models_dir).mkdir(parents=True, exist_ok=True)
            model = cls(pretrain_weights=str(Path(models_dir) / f"rf-detr-{size}.pth"), device=self.device)
        else:
            model = cls.from_checkpoint(str(weights), device=self.device, **_checkpoint_kwargs(weights))
            names = {str(n) for n in model.class_names}
            if not names & {"ball", "sports ball"} or not names & {"person", "player"}:
                raise ValueError(f"{weights}: beklenen sınıflar yok (top ve oyuncu/kişi); modelde: {sorted(names)}")
        # Derlenmiş, optimize çıkarım kopyası; kaynak modeli bellekten bırak (8 GB RAM).
        self._predictor = model.inference(compile=compile, dtype=dtype)
        del model
        self.thresholds = {PERSON: person_threshold, BALL: ball_threshold}
        self._min_thr = min(self.thresholds.values())
        self.name = f"rfdetr-{size}" + (f":{Path(weights).stem}" if weights else "")

    def detect(self, image: np.ndarray) -> Detections:
        d = self._predictor.predict(image, threshold=self._min_thr)
        if len(d) == 0:
            return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, "<U6"))
        # Dikkat: RF-DETR COCO'nun 1 tabanlı resmi ID'lerini kullanır (person=1, sports ball=37);
        # class_names listesinin sırasıyla eşlemek yanlış. Modelin döndürdüğü sınıf adını kullan.
        names = d.data.get("class_name")
        if names is None:
            from rfdetr.assets.coco_classes import COCO_CLASSES
            names = [COCO_CLASSES.get(int(c), "") for c in d.class_id]
        return to_detections(d.xyxy, d.confidence, names, self.thresholds)


def _checkpoint_kwargs(weights: str | Path) -> dict[str, Any]:
    """Eğitim çözünürlüğü: `checkpoint_best_total.pth` bunu saklamaz; yanındaki train_info.json'dan,
    orada boşsa (Colab defteri `RESOLUTION=None` yazabiliyor) training_config.json'dan okunur."""
    for name in ("train_info.json", "training_config.json"):
        f = Path(weights).with_name(name)
        if f.exists():
            data = json.loads(f.read_text())
            # training_config.json'da çözünürlük iç içe bir bölümde durur.
            res = data.get("resolution") or next(
                (v["resolution"] for v in data.values() if isinstance(v, dict) and v.get("resolution")), None)
            if res:
                return {"resolution": int(res)}
    return {}


def to_detections(xyxy: np.ndarray, conf: np.ndarray, names, thresholds: dict[str, float],
                  role_nms_iou: float = 0.7) -> Detections:
    """Model çıktısını sınıf adlarına göre bizim sınıflara çevirir ve eşikler.

    Rol sınıflı modelde aynı kişi iki rolle birden çıkabilir (DETR sorgusu iki sınıfa da puan verir):
    kişiler arasında sınıftan bağımsız NMS uygulanır, en güvenli rol kalır.
    """
    mapped = [_CLASS_MAP.get(str(n), ("", "")) for n in names]
    cls = np.array([m[0] for m in mapped], dtype="<U6")
    role = np.array([m[1] for m in mapped], dtype="<U10")
    xyxy, conf = np.asarray(xyxy, np.float32), np.asarray(conf, np.float32)
    keep = np.array([c in thresholds and s >= thresholds[c] for c, s in zip(cls, conf)], dtype=bool)
    if not (role != "").any():
        return Detections(xyxy[keep], conf[keep], cls[keep])
    persons = np.where(keep & (cls == PERSON))[0]
    if len(persons):
        keep[persons] = False
        keep[persons[_nms(xyxy[persons], conf[persons], role_nms_iou, contain_thr=0.95)]] = True
    return Detections(xyxy[keep], conf[keep], cls[keep], role[keep])


class DetectionStage:
    """Her `every_n` karede bir tespit yapar; sonucu bağlama ve 'detections' tablosuna yazar."""
    name = "detect"

    def __init__(self, detector: Detector, scale: tuple[float, float], every_n: int = 1,
                 ball_strong: float | None = None) -> None:
        self.detector = detector
        self.sx, self.sy = scale
        self.every_n = max(1, every_n)
        # Top eşiği dedektörde "zayıf" eşiğe indirildiyse (histerezis, ball.py) bundan düşük güvenli
        # top satırları `weak=True` yazılır; takipçi ve normal top seçimi onları görmez.
        self.ball_strong = ball_strong

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        if frame.index % self.every_n:
            ctx.state["detections"] = None
            return {}
        det = self.detector.detect(frame.image)
        det.xyxy = det.xyxy * np.array([self.sx, self.sy, self.sx, self.sy], np.float32)
        ctx.state["detections"] = det
        roles = det.role if det.role is not None else [""] * len(det.conf)
        rows = [
            {"t": frame.t, "frame": frame.index, "cls": str(c), "conf": float(s),
             "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
             "role": str(r), "weak": bool(c == BALL and self.ball_strong is not None and s < self.ball_strong)}
            for b, s, c, r in zip(det.xyxy, det.conf, det.cls, roles)
        ]
        return {"detections": rows}


def _nms(xyxy: np.ndarray, conf: np.ndarray, iou_thr: float, contain_thr: float = 0.8) -> np.ndarray:
    """Basit NMS: tutulan indeksler (güvene göre azalan)."""
    order = np.argsort(-conf)
    keep: list[int] = []
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    while len(order):
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        x1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
        y1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
        x2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
        y2 = np.minimum(xyxy[i, 3], xyxy[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        # Küçük kutu büyüğün içinde kalıyorsa da (parçada kesilmiş oyuncu) bastır.
        ios = inter / (np.minimum(area[i], area[rest]) + 1e-9)
        order = rest[(iou <= iou_thr) & (ios <= contain_thr)]
    return np.array(keep, int)


class TiledDetector:
    """Tüm kare + bir bandın örtüşen parçaları; sonuçlar NMS ile birleştirilir.

    RF-DETR kareyi kendi kare girişine küçültür (Small: 512x512). 1280x720 karede uzak
    kenardaki 15-25 px oyuncu modele ~8-13 px gider. Bandı (ör. üst yarı) 3 parçaya
    bölmek bu oyuncuları modele ~2 kat büyük verir. Maliyet: parça sayısı + 1 çıkarım.
    """

    def __init__(self, base: Detector, rows: tuple[float, float] = (0.0, 0.5), cols: int = 3,
                 overlap: float = 0.2, iou_thr: float = 0.5, every_n: int = 1,
                 auto_band: bool = False) -> None:
        if not 0 <= rows[0] < rows[1] <= 1:
            raise ValueError("tile_rows: 0 <= üst < alt <= 1")
        self.base, self.rows, self.cols, self.overlap, self.iou_thr = base, rows, cols, overlap, iou_thr
        # every_n: parçalar yalnız her n karede bir (arada yalnız tüm kare). auto_band: bant,
        # saha maskesinin üst kenarından (uzak taç çizgisi) başlar; yükseklik = rows[1] - rows[0].
        self.every_n, self.auto_band = max(1, every_n), auto_band
        self._count = 0
        self.name = (f"{getattr(base, 'name', 'det')}+tiles{cols}"
                     + (f"/{self.every_n}" if self.every_n > 1 else "") + ("+auto" if auto_band else ""))

    def band(self, image: np.ndarray) -> tuple[float, float]:
        """Döşenecek bant (kare yüksekliği oranı). auto_band: çimin başladığı satırın biraz üstünden."""
        if not self.auto_band:
            return self.rows
        import cv2

        from futbol.frame_filter import grass_mask

        small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
        rows = grass_mask(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)).mean(1)
        hit = np.where(rows >= 0.3)[0]
        if not len(hit):
            return self.rows
        height = self.rows[1] - self.rows[0]
        top = max(0.0, hit[0] / 90 - 0.08)        # uzak kenardaki oyuncunun başı çimin üstünde kalır
        top = min(top, 1.0 - height)
        return top, top + height

    def tiles(self, w: int, h: int, rows: tuple[float, float] | None = None) -> list[tuple[int, int, int, int]]:
        rows = rows or self.rows
        y0, y1 = int(rows[0] * h), int(rows[1] * h)
        tw = w / (self.cols - (self.cols - 1) * self.overlap)
        out = []
        for i in range(self.cols):
            x0 = int(round(i * tw * (1 - self.overlap)))
            out.append((x0, y0, min(w, int(round(x0 + tw))), y1))
        return out

    def detect(self, image: np.ndarray) -> Detections:
        h, w = image.shape[:2]
        self._count += 1
        if (self._count - 1) % self.every_n:
            return self.base.detect(image)
        parts = [self.base.detect(image)]
        for x0, y0, x1, y1 in self.tiles(w, h, self.band(image)):
            d = self.base.detect(np.ascontiguousarray(image[y0:y1, x0:x1]))
            if not len(d):
                continue
            b = d.xyxy + np.array([x0, y0, x0, y0], np.float32)
            # Parçanın iç kenarına değen kutu kesik olabilir: at (komşu parça ya da tüm kare görür).
            m = 2.0
            cut = (((b[:, 0] <= x0 + m) & (x0 > 0)) | ((b[:, 2] >= x1 - m) & (x1 < w))
                   | ((b[:, 1] <= y0 + m) & (y0 > 0)) | ((b[:, 3] >= y1 - m) & (y1 < h)))
            parts.append(Detections(b[~cut], d.conf[~cut], d.cls[~cut],
                                    None if d.role is None else d.role[~cut]))
        xyxy = np.concatenate([p.xyxy for p in parts]).astype(np.float32)
        conf = np.concatenate([p.conf for p in parts]).astype(np.float32)
        cls = np.concatenate([p.cls for p in parts])
        role = None
        if any(p.role is not None for p in parts):
            role = np.concatenate([p.role if p.role is not None else np.full(len(p), "", "<U10") for p in parts])
        keep: list[np.ndarray] = []
        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            keep.append(idx[_nms(xyxy[idx], conf[idx], self.iou_thr)])
        k = np.concatenate(keep) if keep else np.zeros(0, int)
        return Detections(xyxy[k], conf[k], cls[k], None if role is None else role[k])
