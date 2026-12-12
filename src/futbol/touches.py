"""Topa gerçekten kim dokundu: görüntüde yakınlık + topun hızındaki değişim.

Sorun (11.12.2026, elle izlemede: "o iki oyuncu topa müdahale etmiyor"): sahiplik (ball.py) topa
görüntüde en yakın AYAK noktasına bakar. Havadan geçen top, arkadaki oyuncunun ayağına denk
gelince sahte temas (ve sahte pas) çıkıyordu; kafa ve göğüs temasları ise ayağa uzak olduğu
için hiç görülmüyordu. Gerçek temas topun yönünü ya da hızını değiştirir; üzerinden geçip
giden top aynı hızla devam eder.

Kurallar (hız kamera hareketi telafili, piksel/kare, 1080p eşikleri):
  1. Yakınlık: top oyuncu kutusuna `body_ratio` x boy kadar yakınsa o kare o oyuncunundur
     (kafa, göğüs); değilse ball tablosundaki ayak-yakınlığı sahibi kalır.
  2. Kırılma: topun gelişi ile gidişi arasındaki hız farkı büyükse (>= `min_dv` ve hızlı
     olanın `rel_dv` katı) ve o noktaya `kink_ratio` x boy içinde bir oyuncu varsa, o oyuncu
     dokunmuştur (top temas karesinde tespit edilememiş olsa bile). Yerçekimi hızı yavaş
     yavaş değiştirir; bu eşiğin altında kalır.
  3. Üzerinden geçme: kısa (< `short_s`) bir yakınlık bölümünde top hızlı ilerliyorsa ve o
     oyuncuya ait bir kırılma yoksa temas yoktur.
"""

from __future__ import annotations

import math
from typing import Any

Vec = tuple[float, float]


def warp(p: Vec, f0: int, f1: int, cams: dict[int, tuple]) -> Vec:
    """f0 karesindeki noktayı kamera hareketiyle f1 karesine taşır."""
    x, y = p
    for f in range(f0 + 1, f1 + 1):
        if f in cams:
            a, b, tx, c, d, ty = cams[f]
            x, y = a * x + b * y + tx, c * x + d * y + ty
    return x, y


def velocity(det: dict[int, Vec], cams: dict, f_from: int, f_to: int) -> Vec | None:
    """[f_from, f_to] içindeki ilk ve son tespitten ortalama hız; en az 2 kare ara gerekir."""
    fs = [f for f in range(f_from, f_to + 1) if f in det]
    if len(fs) < 2 or fs[-1] - fs[0] < 2:
        return None
    x0, y0 = warp(det[fs[0]], fs[0], fs[-1], cams)
    x1, y1 = det[fs[-1]]
    n = fs[-1] - fs[0]
    return (x1 - x0) / n, (y1 - y0) / n


def box_distance(p: Vec, box: tuple[float, float, float, float]) -> float:
    """Noktanın kutuya uzaklığı, kutu boyu biriminde (içerideyse 0)."""
    x, y = p
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - x, 0.0, x - x2), max(y1 - y, 0.0, y - y2)) / max(1.0, y2 - y1)


def nearest_body(p: Vec, boxes: dict[int, tuple], ratio: float) -> int:
    """Kutusu noktaya `ratio` x boy içinde olan en yakın oyuncu (eşitlikte ayağı yakın olan); yoksa -1."""
    best, key = -1, None
    for i, b in boxes.items():
        d = box_distance(p, b)
        if d <= ratio:
            k = (d, math.hypot((b[0] + b[2]) / 2 - p[0], b[3] - p[1]) / max(1.0, b[3] - b[1]))
            if key is None or k < key:
                best, key = i, k
    return best


def find_kinks(det: dict[int, Vec], cams: dict, boxes: dict[int, dict[int, tuple]], fps: float,
               kink_ratio: float = 0.6, min_dv: float = 7.0, rel_dv: float = 0.55,
               max_gap_s: float = 0.6, scale: float = 1.0) -> list[dict[str, int]]:
    """Kural 2: [{frame, owner}], kare sırasında. `frame` temasın atandığı tespit karesi."""
    win = max(3, int(round(0.24 * fps)))
    gap = int(round(max_gap_s * fps))
    found = []
    for f in sorted(det):
        vin = velocity(det, cams, f - win, f)
        nxt = next((g for g in range(f + 1, f + gap + 1) if g in det), None)
        if vin is None or nxt is None:
            continue
        vout = velocity(det, cams, nxt, nxt + win)
        if vout is None:
            continue
        dv = math.dist(vin, vout)
        fast = max(math.hypot(*vin), math.hypot(*vout))
        if dv >= max(min_dv * scale, rel_dv * fast):
            found.append((dv / max(fast, 1e-6), f, nxt))
    done: list[int] = []
    out = []
    for _, f, nxt in sorted(found, reverse=True):      # en keskin kırılma önce
        if any(abs(f - g) <= win for g in done):
            continue
        # Temas f ile nxt arasında: uçlardaki tespitlerden oyuncuya yakın olanı al.
        best = None
        for g in (f, nxt):
            i = nearest_body(det[g], boxes.get(g, {}), kink_ratio)
            if i >= 0:
                d = box_distance(det[g], boxes[g][i])
                if best is None or d < best[0]:
                    best = (d, i, g)
        if best is None:
            continue
        done.append(f)
        out.append({"frame": best[2], "owner": best[1]})
    return sorted(out, key=lambda k: k["frame"])


def touch_owners(frames: list[int], owners: list[int], det: dict[int, Vec],
                 boxes: dict[int, dict[int, tuple]], kinks: list[dict[str, int]],
                 body_ratio: float = 0.2) -> list[int]:
    """Kural 1 ve 2: kare başına dokunan oyuncu (yoksa -1). `owners` ball tablosunun sahibi."""
    out = []
    for f, o in zip(frames, owners):
        if f in det:
            near = nearest_body(det[f], boxes.get(f, {}), body_ratio)
            o = near if near >= 0 else o
        out.append(o)
    idx = {f: k for k, f in enumerate(frames)}
    for kink in kinks:
        for h in (kink["frame"], kink["frame"] + 1):
            if h in idx:
                out[idx[h]] = kink["owner"]
    return out


def is_flyby(spell: dict[str, Any], det: dict[int, Vec], cams: dict, kinks: list[dict[str, int]],
             fps: float, short_s: float = 0.4, min_speed: float = 6.0, scale: float = 1.0) -> bool:
    """Kural 3: top bu oyuncunun yanından, ona ait bir kırılma olmadan hızla mı geçti?"""
    a, b = spell["start"], spell["end"]
    if (b - a + 1) / fps >= short_s:
        return False
    win = max(3, int(round(0.24 * fps)))
    v = velocity(det, cams, a, b + win)
    if v is None or math.hypot(*v) < min_speed * scale:
        return False
    return not any(k["owner"] == spell["owner"] and a - win <= k["frame"] <= b + win for k in kinks)
