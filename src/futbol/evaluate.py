"""Detection accuracy measurement: matching, precision / recall and AP.

AP is computed here to avoid adding a pycocotools dependency: as in COCO, greedy matching
within an image in order of confidence, and the mean of 101-point interpolated precision.

Boxes are xyxy (pixels). A prediction that matches an "ignored" ground-truth label counts as
neither right nor wrong; subgroup measurements (e.g. blurred balls only) are done this way.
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
    """Matching of one class over all images (predictions in descending order of confidence)."""
    conf: np.ndarray            # (P,) ignored ones removed
    tp: np.ndarray              # (P,) bool
    pred_ref: list[tuple[str, int]]   # (image, prediction index): same order as conf
    gt_conf: dict[str, np.ndarray]    # image -> confidence of the prediction that found each label (-1: none)
    n_gt: int                   # number of ground-truth labels that are not ignored


def match(preds: dict[str, tuple[np.ndarray, np.ndarray]], gts: dict[str, np.ndarray],
          iou_thr: float, ignore: dict[str, np.ndarray] | None = None) -> Match:
    """preds: image -> (boxes, confidences). gts: image -> boxes."""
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
            # First try to match labels that are not ignored.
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
    """101-point AP (COCO). nan if there are no ground-truth labels."""
    if m.n_gt == 0:
        return float("nan")
    if not len(m.tp):
        return 0.0
    tp = np.cumsum(m.tp)
    recall = tp / m.n_gt
    precision = tp / np.arange(1, len(m.tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]   # running maximum from the right (envelope)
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
    """95% confidence interval of a proportion (Wilson, for small samples)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)
