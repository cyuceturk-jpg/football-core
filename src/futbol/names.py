"""İzlere okunur ad: "Beyaz Player1", "Lacivert Player3" (11.12.2026).

Takım adı formanın renginden (appearance tablosundaki Lab medyanı), numara takım içinde izin ilk
göründüğü sıradan gelir. Kaleci ve hakem takım ayrımında "diğer" olduğundan "Diğer" adını alır.

Sınır: ad bir İZE verilir, gerçek oyuncuya değil. Takip kopunca aynı oyuncu yeni numara alır
(forma numarası okuma ve kimlik eşleştirme henüz yok). Forma numarası değildir.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from futbol.io.sink import read_run_table

_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def color_name(lab: tuple[float, float, float]) -> str:
    """OpenCV 8 bit Lab (L 0-255, a ve b 128 ortalı) -> forma rengi adı."""
    lum, a, b = float(lab[0]), float(lab[1]) - 128, float(lab[2]) - 128
    chroma = (a * a + b * b) ** 0.5
    if lum >= 180 and chroma < 20:
        return "Beyaz"
    if a >= 15:
        return "Kırmızı" if b < a + 15 else "Turuncu"
    if b >= 25:
        return "Sarı"
    if a <= -15:
        return "Yeşil"
    if b <= -3 and lum < 190:
        return "Lacivert" if lum < 150 else "Mavi"
    return "Siyah" if lum < 80 else "Gri"


def player_names(run_dir: str | Path) -> dict[int, str]:
    """{iz: ad}. Takım ya da renk tablosu yoksa boş."""
    tf = read_run_table(run_dir, "team_frames")
    ap = read_run_table(run_dir, "appearance")
    trk = read_run_table(run_dir, "tracks")
    if not tf or not ap or not trk:
        return {}
    team_at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
    votes: dict[int, list[int]] = {}
    for i, t in zip(tf["track_id"], tf["team"]):
        votes.setdefault(int(i), []).append(int(t))
    team_of = {i: int(np.bincount(v).argmax()) for i, v in votes.items()}

    colors: dict[int, list] = {0: [], 1: []}
    for f, i, lum, a, b in zip(ap["frame"], ap["track_id"], ap["L"], ap["a"], ap["b"]):
        t = team_at.get((f, i))
        if t in colors:
            colors[t].append((lum, a, b))
    label = {t: color_name(np.median(np.array(v), 0)) if v else f"Takım {'AB'[t]}" for t, v in colors.items()}
    if label[0] == label[1]:
        label = {t: f"{n} {'AB'[t]}" for t, n in label.items()}
    label[2] = "Diğer"

    first: dict[int, tuple[int, float]] = {}
    for f, i, x in zip(trk["frame"], trk["track_id"], trk["foot_x"]):
        if int(i) not in first or (f, x) < first[int(i)]:
            first[int(i)] = (int(f), float(x))
    count: dict[int, int] = {}
    names = {}
    for i in sorted(first, key=lambda i: first[i]):
        t = team_of.get(i)
        if t is None:
            continue
        count[t] = count.get(t, 0) + 1
        names[i] = f"{label[t]} Player{count[t]}"
    return names


def short(name: str) -> str:
    """Video üstü etiket (cv2 Türkçe harf çizemez): "Beyaz Player1" -> "Beyaz P1"."""
    return name.replace("Player", "P").translate(_ASCII)
