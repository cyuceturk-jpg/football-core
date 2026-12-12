"""Tespit doğruluğu ölçümü: eşleştirme, precision / recall ve AP (docs/13).

pycocotools bağımlılığı eklememek için AP burada hesaplanır: COCO'daki gibi güvene göre sıralı,
görüntü içinde açgözlü eşleştirme ve 101 noktalı ara değerli precision ortalaması.

Kutular xyxy (piksel). "Yok sayılan" (ignore) doğru etiketle eşleşen tahmin ne doğru ne yanlış
sayılır; alt grup ölçümleri (ör. yalnız bulanık top) böyle yapılır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass
class Match:
    """Bir sınıfın tüm görüntülerdeki eşleştirmesi (tahminler güvene göre azalan sırada)."""
    conf: np.ndarray            # (P,) yok sayılanlar çıkarılmış
    tp: np.ndarray              # (P,) bool
    pred_ref: list[tuple[str, int]]   # (görüntü, tahmin indeksi): conf ile aynı sıra
    gt_conf: dict[str, np.ndarray]    # görüntü -> her doğru etiketi bulan tahminin güveni (-1: yok)
    n_gt: int                   # yok sayılmayan doğru etiket sayısı


def match(preds: dict[str, tuple[np.ndarray, np.ndarray]], gts: dict[str, np.ndarray],
          iou_thr: float, ignore: dict[str, np.ndarray] | None = None) -> Match:
    """preds: görüntü -> (kutular, güvenler). gts: görüntü -> kutular."""
    ignore = ignore or {}
    rows: list[tuple[float, bool, str, int]] = []
    gt_conf: dict[str, np.ndarray] = {}
    n_gt = 0
    for img in sorted(set(preds) | set(gts)):
        g = np.asarray(gts.get(img, np.zeros((0, 4))), float).reshape(-1, 4)
        ig = np.asarray(ignore.get(img, np.zeros(len(g), bool)), bool)
        boxes, conf = preds.get(img, (np.zeros((0, 4)), np.zeros(0)))
        n_gt += int((~ig).sum())
        found = np.full(len(g), -1.0)
        ious = iou_matrix(boxes, g)
        for i in np.argsort(-np.asarray(conf), kind="stable"):
            free = (found < 0) & (ious[i] >= iou_thr) if len(g) else np.zeros(0, bool)
            # Önce yok sayılmayan etiketlerle eşleşmeyi dene.
            cand = np.where(free & ~ig)[0]
            if not len(cand):
                cand = np.where(free & ig)[0]
            if len(cand):
                j = cand[np.argmax(ious[i, cand])]
                found[j] = conf[i]
                if ig[j]:
                    continue
                rows.append((float(conf[i]), True, img, int(i)))
            else:
                rows.append((float(conf[i]), False, img, int(i)))
        gt_conf[img] = found
    rows.sort(key=lambda r: -r[0])
    return Match(np.array([r[0] for r in rows]), np.array([r[1] for r in rows], bool),
                 [(r[2], r[3]) for r in rows], gt_conf, n_gt)


def average_precision(m: Match) -> float:
    """101 noktalı AP (COCO). Doğru etiket yoksa nan."""
    if m.n_gt == 0:
        return float("nan")
    if not len(m.tp):
        return 0.0
    tp = np.cumsum(m.tp)
    recall = tp / m.n_gt
    precision = tp / np.arange(1, len(m.tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]   # sağdan en büyük (zarf)
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def precision_recall(m: Match, conf_thr: float) -> dict[str, float | int]:
    keep = m.conf >= conf_thr
    tp = int(m.tp[keep].sum())
    fp = int(keep.sum()) - tp
    return {"tp": tp, "fp": fp, "fn": m.n_gt - tp, "n_gt": m.n_gt,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / m.n_gt if m.n_gt else float("nan")}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Oranın %95 güven aralığı (küçük örneklem için Wilson)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)
