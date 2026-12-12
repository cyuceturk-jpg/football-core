"""Kamera hareketi: ardışık kareler arası 2B afin dönüşüm (kaydırma, dönme, ölçek).

Topu takip eden / pan-tilt-zoom yapan kamerada sahaya göre sabit bir nokta
(penaltı noktası, saha çizgisi) görüntüde kayar. Sabit mi hareketli mi diye
karar vermek için bu kayma telafi edilmelidir.

Yöntem: küçültülmüş gri karede köşe noktaları (goodFeaturesToTrack), Lucas-Kanade
optik akışı ile bir sonraki karede bulunur, RANSAC ile kısmi afin (4 serbestlik)
uydurulur. Hareket eden oyuncular aykırı değer olarak elenir. Lisans: OpenCV Apache-2.0.

Bu tam bir kalibrasyon değil (perspektif yok); kısa aralıkta "bu nokta sahaya göre
yerinde mi" sorusu için yeterli. Homografi (docs/08 madde 4) gelince onun yerine
saha koordinatı kullanılabilir.

`affine` satırı: önceki karenin ORİJİNAL pikselini bu karenin orijinal pikseline taşır:
    [x', y'] = [[a, b, tx], [c, d, ty]] @ [x, y, 1]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.io.source import Frame

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # a, b, tx, c, d, ty


def apply(m: tuple[float, ...], x: float, y: float) -> tuple[float, float]:
    a, b, tx, c, d, ty = m
    return a * x + b * y + tx, c * x + d * y + ty


def compose(m2: tuple[float, ...], m1: tuple[float, ...]) -> tuple[float, ...]:
    """Önce m1 sonra m2."""
    A1 = np.array([[m1[0], m1[1], m1[2]], [m1[3], m1[4], m1[5]], [0, 0, 1]])
    A2 = np.array([[m2[0], m2[1], m2[2]], [m2[3], m2[4], m2[5]], [0, 0, 1]])
    r = A2 @ A1
    return (r[0, 0], r[0, 1], r[0, 2], r[1, 0], r[1, 1], r[1, 2])


class CameraMotionStage:
    name = "camera"

    def __init__(self, scale: tuple[float, float], width: int = 960, max_corners: int = 300) -> None:
        # width: tahmin genişliği. Ölçüm (docs/09): 24 karelik ufukta artık hata p90
        # 640 px: 9,4 px, 960 px: 6,2 px, 1280 px: 5,0 px (maliyet ~2x). 960 seçildi.
        import cv2

        self._cv2 = cv2
        self.sx, self.sy = scale        # çalışma -> orijinal piksel
        self.width = width
        self.max_corners = max_corners
        self._prev = None
        self._k = 1.0                   # küçültülmüş -> çalışma pikseli
        self.failures = 0

    def _estimate(self, gray: np.ndarray) -> tuple[tuple[float, ...], float]:
        cv2 = self._cv2
        prev = self._prev
        pts = cv2.goodFeaturesToTrack(prev, self.max_corners, 0.01, 8)
        if pts is None or len(pts) < 12:
            return IDENTITY, 0.0
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 12:
            return IDENTITY, 0.0
        m, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5)
        if m is None:
            return IDENTITY, 0.0
        return tuple(float(v) for v in m.ravel()), float(inl.mean())

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        cv2 = self._cv2
        img = frame.image
        h, w = img.shape[:2]
        self._k = w / self.width
        small = cv2.resize(img, (self.width, int(round(h / self._k))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        if self._prev is None or not ctx.state.get("frame_ok", True):
            m, inl = IDENTITY, 0.0
            reset = True
        else:
            ms, inl = self._estimate(gray)
            if inl == 0.0:
                self.failures += 1
            # Küçük kare -> orijinal piksel: S @ M @ S^-1, S = diag(k*sx, k*sy)
            kx, ky = self._k * self.sx, self._k * self.sy
            a, b, tx, c, d, ty = ms
            m = (a, b * kx / ky, tx * kx, c * ky / kx, d, ty * ky)
            reset = False
        self._prev = gray
        ctx.state["camera"] = m
        return {"camera": [{"t": frame.t, "frame": frame.index, "a": m[0], "b": m[1], "tx": m[2],
                            "c": m[3], "d": m[4], "ty": m[5], "inliers": round(inl, 3),
                            "reset": reset}]}
