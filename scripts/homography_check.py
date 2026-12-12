"""Homografi noktalarını gözle kontrol etmek için kare çizer.

Çıktı: klibin noktaların ait olduğu karesi + 100 px'lik ızgara (koordinat etiketli) + girilen
noktalar (numaralı, sarı) + bu noktalardan hesaplanan saha çizgileri (camgöbeği) + her noktanın
yeniden izdüşüm hatası. Çizgiler gerçek saha çizgilerinin üstüne oturuyorsa noktalar doğru.

Orta yuvarlağın görüntüde en sol/sağ noktası perspektif yüzünden sahada tam (52.5±9.15, 34) değildir.
`--extremes 4L,5R` bu noktaların (1'den sayılır) saha koordinatını homografiyle yinelemeli hesaplar ve
yazdırır; çıkan değer YAML'a elle girilir.

Kullanım:
    python scripts/homography_check.py data/clips/<klip>.mp4 configs/homography/<klip>.yaml \
        --out runs/_homografi/<klip>.png [--extremes 4L,5R] [--frame 250 [--run runs/<koşu> [--tiles x.png]]]

Anahtar kare girme akışı: (1) --frame F --run R --tiles t.png ile taşınmış H'nin çizgileri ve noktaların
çevresinden kırpıntılar; (2) kırpıntılardan gerçek konumları oku, YAML'da keyframes: altına yaz;
(3) --frame F ile kontrol et (hata birkaç px, çizgiler oturmalı); (4) futbol-radar.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from futbol.radar import homography_from_points, pitch_lines, project


def draw(frame: np.ndarray, cfg: dict, grid: int = 100, H: np.ndarray | None = None) -> tuple[np.ndarray, list[float]]:
    """cfg["points"] boşsa ve H verilmişse yalnızca H ile çizgiler çizilir (koşudaki taşınmış H)."""
    img = frame.copy()
    h, w = img.shape[:2]
    for x in range(0, w, grid):
        cv2.line(img, (x, 0), (x, h), (80, 80, 80), 1)
        cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for y in range(0, h, grid):
        cv2.line(img, (0, y), (w, y), (80, 80, 80), 1)
        cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    pts = cfg["points"]
    if pts:
        H = homography_from_points(pts)
    if H is None:
        return img, []
    for line in pitch_lines(cfg.get("pitch_length", 105.0), cfg.get("pitch_width", 68.0)):
        # Çizgiyi sık örnekle: perspektifte düz kalır ama kamera arkasına düşen parçaları ele
        dense = np.concatenate([np.linspace(a, b, 40) for a, b in zip(line[:-1], line[1:])])
        p = np.c_[dense, np.ones(len(dense))] @ H.T
        ok = p[:, 2] > 0
        xy = p[:, :2] / p[:, 2:3]
        for (a, b), oa, ob in zip(zip(xy[:-1], xy[1:]), ok[:-1], ok[1:]):
            if oa and ob and np.all(np.abs(np.r_[a, b]) < 1e5):
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 255, 0), 2)
    errs = []
    if not pts:
        return img, errs
    reproj = project(H, np.array([p["pitch"] for p in pts], float))
    for i, (p, r) in enumerate(zip(pts, reproj), 1):
        e = float(np.hypot(r[0] - p["image"][0], r[1] - p["image"][1]))
        x, y = (int(round(v)) for v in p["image"])
        errs.append(e)
        cv2.circle(img, (x, y), 9, (0, 255, 255), 2)
        cv2.drawMarker(img, (int(r[0]), int(r[1])), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, f"{i} ({e:.0f}px)", (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img, errs


def refine_circle_extremes(points: list[dict], which: list[tuple[int, str]], iters: int = 10,
                           center=(52.5, 34.0), radius: float = 9.15) -> list[dict]:
    """Orta yuvarlağın görüntüde en sol ("L") / en sağ ("R") noktası olarak girilen noktaların saha
    koordinatını, homografi ile o uca düşen yuvarlak noktasına yinelemeli olarak eşitler.
    which: (0'dan sıra, "L"|"R"). Girdiyi değiştirmez, yeni liste döner."""
    pts = [dict(p) for p in points]
    a = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
    circ = np.c_[center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)]
    for _ in range(iters):
        im = project(homography_from_points(pts), circ)
        for i, side in which:
            j = int(np.argmin(im[:, 0]) if side == "L" else np.argmax(im[:, 0]))
            pts[i]["pitch"] = [round(float(circ[j, 0]), 2), round(float(circ[j, 1]), 2)]
    return pts


# Kırpıntı yardımcısı için bilinen saha noktaları (metre)
LANDMARKS = {
    "orta_uzak": (52.5, 0), "orta_yakin": (52.5, 68), "orta_nokta": (52.5, 34),
    "orta_yuv_ust": (52.5, 24.85), "orta_yuv_alt": (52.5, 43.15),
    "Lceza_uzak": (16.5, 13.84), "Lceza_yakin": (16.5, 54.16), "Lyay_ust": (16.5, 26.69),
    "Lyay_alt": (16.5, 41.31), "Lkale_uzak": (5.5, 24.84), "Lkale_yakin": (5.5, 43.16),
    "Rceza_uzak": (88.5, 13.84), "Rceza_yakin": (88.5, 54.16), "Ryay_ust": (88.5, 26.69),
    "Ryay_alt": (88.5, 41.31), "Rkale_uzak": (99.5, 24.84), "Rkale_yakin": (99.5, 43.16),
    "Lkose_uzak": (0, 0), "Rkose_uzak": (105, 0), "Lkose_yakin": (0, 68), "Rkose_yakin": (105, 68),
}


def landmark_tiles(frame: np.ndarray, H: np.ndarray, r: int = 50, s: int = 4) -> tuple[np.ndarray | None, dict]:
    """Anahtar kare girerken yardımcı: H'nin (ör. koşudaki taşınmış H) tahmin ettiği yerin çevresinden
    her bilinen saha noktası için 4x büyütülmüş, 10 px ızgaralı (50 px kırmızı) kırpıntı. Gerçek konum
    kırpıntıdan okunur: orijinal piksel = kırpıntı başlangıcı + yerel piksel / s."""
    h, w = frame.shape[:2]
    tiles, where = [], {}
    for name, p in LANDMARKS.items():
        x, y = project(H, np.array([p], float))[0]
        if not (r <= x < w - r and r <= y < h - r):
            continue
        x0, y0 = int(x) - r, int(y) - r
        where[name] = (x0, y0)
        c = cv2.resize(frame[y0:y0 + 2 * r, x0:x0 + 2 * r], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        for v in range((x0 // 10 + 1) * 10, x0 + 2 * r, 10):
            cv2.line(c, ((v - x0) * s, 0), ((v - x0) * s, 2 * r * s), (0, 0, 255) if v % 50 == 0 else (40, 40, 40), 1)
            if v % 20 == 0:
                cv2.putText(c, str(v), ((v - x0) * s + 2, 12), 0, 0.4, (255, 255, 255), 1)
        for v in range((y0 // 10 + 1) * 10, y0 + 2 * r, 10):
            cv2.line(c, (0, (v - y0) * s), (2 * r * s, (v - y0) * s), (0, 0, 255) if v % 50 == 0 else (40, 40, 40), 1)
            if v % 20 == 0:
                cv2.putText(c, str(v), (2, (v - y0) * s - 2), 0, 0.4, (255, 255, 255), 1)
        cv2.putText(c, name, (5, 2 * r * s - 8), 0, 0.6, (0, 255, 255), 2)
        tiles.append(c)
    if not tiles:
        return None, where
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), where


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("video", type=Path)
    p.add_argument("points", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frame", type=int, default=None,
                   help="çizilecek kare; YAML'da o karenin noktaları (keyframes) yoksa yalnızca ızgara")
    p.add_argument("--run", type=Path, default=None,
                   help="koşu klasörü: --frame için koşunun homography tablosundaki taşınmış H'yi de çizer")
    p.add_argument("--tiles", type=Path, default=None,
                   help="bilinen saha noktalarının çevresinden büyütülmüş kırpıntılar (--run ile)")
    p.add_argument("--extremes", default="", help="yuvarlak uç noktaları, örn. 4L,5R (1'den sayılır)")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.points.read_text())
    frame_no = int(cfg.get("frame", 0)) if a.frame is None else a.frame
    if frame_no != int(cfg.get("frame", 0)):
        kf = {int(k["frame"]): k["points"] for k in cfg.get("keyframes") or []}
        cfg = {**cfg, "points": kf.get(frame_no, [])}
    H = None
    if a.run is not None and not cfg["points"]:
        from futbol.io.sink import read_run_table

        h = read_run_table(a.run, "homography") or {"frame": []}
        if frame_no in h["frame"]:
            k = h["frame"].index(frame_no)
            H = np.array([[h[f"h{i}{j}"][k] for j in range(3)] for i in range(3)])
    cap = cv2.VideoCapture(str(a.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("kare okunamadı")
    img, errs = draw(frame, cfg, H=H)
    if a.tiles is not None and H is not None:
        t, where = landmark_tiles(frame, H)
        if t is not None:
            a.tiles.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.tiles), t)
            print("kırpıntı başlangıçları:", where)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), img)
    for i, (pt, e) in enumerate(zip(cfg["points"], errs), 1):
        print(f"{i}: image={pt['image']} pitch={pt['pitch']} hata={e:.1f}px  {pt.get('note', '')}")
    print(a.out)
    if a.extremes:
        which = [(int(t[:-1]) - 1, t[-1].upper()) for t in a.extremes.split(",")]
        for i, _ in which:
            print(f"hesaplı saha koord. {i + 1}: {refine_circle_extremes(cfg['points'], which)[i]['pitch']}")


if __name__ == "__main__":
    main()
