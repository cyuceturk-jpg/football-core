"""Homografi prototipi ve kuşbakışı radar (docs/08 madde 4, ilk adım).

Yöntem:
  1. İlk karede elle girilen >= 4 görüntü <-> saha noktasından homografi H_0 (saha metre -> görüntü
     orijinal pikseli), `cv2.findHomography` (4'ten fazla noktada en küçük kareler).
  2. Kareden kareye taşıma: kamera aşamasının (camera.py) ardışık kare dönüşümü A_t (önceki kare
     orijinal pikseli -> bu kare) ile H_t = A_t @ H_{t-1}.
  3. Oyuncunun ayak noktası (kutunun alt ortası) H_t^-1 ile saha koordinatına izdüşer -> radar.
  4. Anahtar kareler (isteğe bağlı, YAML `keyframes:`): ara karelere de elle nokta girilir. İki anahtar
     kare arasında ileri ve geri taşınan H zamana göre karıştırılır (chain_homographies); birikmiş
     kayma böylece düzeltilir. Her anahtar karede "ileri taşınmış H" ile "elle H" farkı metre olarak
     radar_summary.json'a yazılır (drift_at_keyframes): taşımanın kaymasının doğrudan ölçüsü.

Saha dışı görevli eleme (11.12.2026; ölçüm: docs/13):
  Rol sınıflı fine-tune modeli reklam panosu önündeki sarı yelekli görevlileri "hakem" sanıyor.
  Homografi onların sahaya göre konumunu verir: rolü "referee" olan ve karelerinin en az
  `min_ratio`'sinde saha dikdörtgeninin `margin_m` dışında kalan iz `excluded` tablosuna yazılır
  (render çizmez, stats saymaz). Yan hakem çizginin hemen dışında koşar (0-2 m); `margin_m` onu
  içeride tutar. Yalnız rolü "referee" olan izler elenir, oyuncu ve kaleciye dokunulmaz.

Bilinen sınırlar (prototip):
  - A_t kısmi afin (kaydırma, dönme, ölçek): kameranın pan/tilt'i perspektifi de değiştirir, bu
    modellenmez. Hata zamanla birikir (camera.py ölçümü: 24 karede p90 ~6 px; 30 sn'de metrelerce
    olabilir, ölçülmeli). Kalıcı çözüm: belirli aralıkla saha çizgisi eşleştirmesiyle H'yi düzeltmek.
  - Kamera sıfırlaması (kesme, atılan kare) sonrası H bilinmez: sonraki anahtar kareye kadar radar
    yazılmaz (anahtar kareden geriye taşıma kesmeye kadar uzanır).
  - Koşu sonrası çalışır ve tabloları tek seferde okur (klip ölçeğinde; maç ölçeği için pencere
    pencere okunmalı).

Kullanım:
    futbol-radar runs/<koşu> --points configs/homography/<klip>.yaml   # radar + homography tabloları
    futbol-render runs/<koşu> --radar                                   # köşede radar, sahada çizgiler
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from futbol.io.sink import read_run_table

L, W = 105.0, 68.0


def pitch_lines(length: float = L, width: float = W, n_arc: int = 48) -> list[np.ndarray]:
    """Saha çizgileri (metre), her biri (N,2) çoklu çizgi. FIFA ölçüleri."""
    lines = [np.array([[0, 0], [length, 0], [length, width], [0, width], [0, 0]], float),
             np.array([[length / 2, 0], [length / 2, width]], float)]
    a = np.linspace(0, 2 * np.pi, n_arc)
    lines.append(np.c_[length / 2 + 9.15 * np.cos(a), width / 2 + 9.15 * np.sin(a)])
    for x0, s in ((0.0, 1), (length, -1)):
        for d, h in ((16.5, 40.32), (5.5, 18.32)):     # ceza sahası, kale alanı
            y0 = (width - h) / 2
            lines.append(np.array([[x0, y0], [x0 + s * d, y0], [x0 + s * d, y0 + h], [x0, y0 + h]], float))
        # Ceza yayı: penaltı noktası (11 m) merkezli 9,15 m yayın ceza sahası dışında kalan kısmı
        ang = np.arccos((16.5 - 11.0) / 9.15)
        t = np.linspace(-ang, ang, 16)
        lines.append(np.c_[x0 + s * (11.0 + 9.15 * np.cos(t)), width / 2 + 9.15 * np.sin(t)])
    return lines


def spots(length: float = L, width: float = W) -> np.ndarray:
    """Penaltı noktaları ve orta nokta (metre). Konuma özel top kuralı için (docs/08 not 1)."""
    return np.array([[11.0, width / 2], [length / 2, width / 2], [length - 11.0, width / 2]])


def homography_from_points(points: list[dict[str, Any]]) -> np.ndarray:
    """Saha (metre) -> görüntü (orijinal piksel) homografisi."""
    import cv2

    src = np.array([p["pitch"] for p in points], np.float64)
    dst = np.array([p["image"] for p in points], np.float64)
    if len(src) < 4:
        raise ValueError("homografi için en az 4 nokta gerekli")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("homografi hesaplanamadı (noktalar aynı doğru üzerinde olabilir)")
    return H / H[2, 2]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(N,2) noktaları H ile taşır."""
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _affine3(r: dict[str, Any]) -> np.ndarray:
    return np.array([[r["a"], r["b"], r["tx"]], [r["c"], r["d"], r["ty"]], [0.0, 0.0, 1.0]])


def load_keyframes(cfg: dict[str, Any]) -> list[tuple[int, list[dict[str, Any]]]]:
    """YAML'dan anahtar kareler: üst düzey `frame` + `points` ilki, `keyframes:` listesi ek kareler.
    Kare numarasına göre sıralı (kare, noktalar) listesi döner."""
    keys = [(int(cfg.get("frame", 0)), cfg["points"])]
    keys += [(int(k["frame"]), k["points"]) for k in cfg.get("keyframes") or []]
    frames = [f for f, _ in keys]
    if len(set(frames)) != len(frames):
        raise ValueError(f"aynı kare iki kez anahtar kare: {frames}")
    return sorted(keys, key=lambda x: x[0])


def _norm(H: np.ndarray) -> np.ndarray:
    return H / H[2, 2]


def chain_homographies(frames: list[int], A: dict[int, np.ndarray], reset: dict[int, bool],
                       keys: dict[int, np.ndarray]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Her kare için H'yi anahtar karelerden kamera hareketiyle taşır.

    İleri: H_t = A_t @ H_{t-1} (en yakın önceki anahtar kareden). Geri: H_{t-1} = A_t^-1 @ H_t (en
    yakın sonraki anahtar kareden). İki anahtar kare arasında ikisi zamana göre doğrusal karıştırılır:
    w = (t - k_i) / (k_{i+1} - k_i), H = (1-w)·H_ileri + w·H_geri (h22 = 1 normalize). Böylece
    anahtar karede sıçrama olmaz, birikmiş kayma aradaki karelere dağılır. Kesme (reset) zinciri keser.
    Dönüş: (kare -> karışık H, anahtar kare -> o kareye ileri taşınmış H; kayma ölçümü için)."""
    fwd: dict[int, tuple[np.ndarray, int]] = {}
    arrived: dict[int, np.ndarray] = {}
    H, src = None, None
    for f in frames:
        if H is not None:
            H = None if reset[f] else _norm(A[f] @ H)
        if f in keys:
            if H is not None:
                arrived[f] = H
            H, src = keys[f], f
        if H is not None:
            fwd[f] = (H, src)
    bwd: dict[int, tuple[np.ndarray, int]] = {}
    H, src = None, None
    for i in range(len(frames) - 1, -1, -1):
        f = frames[i]
        if H is not None:
            nxt = frames[i + 1]
            H = None if reset[nxt] else _norm(np.linalg.inv(A[nxt]) @ H)
        if f in keys:
            H, src = keys[f], f
        if H is not None:
            bwd[f] = (H, src)
    out: dict[int, np.ndarray] = {}
    for f in frames:
        a, b = fwd.get(f), bwd.get(f)
        if a and b and a[1] != b[1]:
            w = (f - a[1]) / (b[1] - a[1])
            out[f] = _norm((1 - w) * a[0] + w * b[0])
        elif a or b:
            out[f] = (a or b)[0]
    return out, arrived


def outside_distance(px: np.ndarray, py: np.ndarray, length: float = L, width: float = W) -> np.ndarray:
    """Noktanın saha dikdörtgenine uzaklığı (metre); sahanın içinde 0."""
    dx = np.maximum(np.maximum(-px, px - length), 0.0)
    dy = np.maximum(np.maximum(-py, py - width), 0.0)
    return np.hypot(dx, dy)


def outside_officials(roles: dict[int, str], radar_rows: list[dict[str, Any]], margin_m: float = 2.0,
                      min_ratio: float = 0.5, role: str = "referee") -> list[dict[str, Any]]:
    """Rolü `role` olan ve karelerinin >= min_ratio'sinde sahanın margin_m dışında kalan izler."""
    by_track: dict[int, list[dict[str, Any]]] = {}
    for r in radar_rows:
        by_track.setdefault(int(r["track_id"]), []).append(r)
    out = []
    for tid, rs in sorted(by_track.items()):
        if roles.get(tid) != role:
            continue
        d = outside_distance(np.array([r["px"] for r in rs]), np.array([r["py"] for r in rs]))
        ratio = float((d > margin_m).mean())
        if ratio >= min_ratio:
            out.append({"t": float(min(r["t"] for r in rs)), "track_id": tid, "role": role,
                        "frames": len(rs), "outside_ratio": round(ratio, 3),
                        "median_dist_m": round(float(np.median(d)), 2)})
    return out


def excluded_track_ids(run_dir: str | Path) -> set[int]:
    """`futbol-radar`ın elediği izler (yoksa boş küme)."""
    t = read_run_table(Path(run_dir), "excluded")
    return {int(i) for i in t["track_id"]} if t else set()


def track_roles(trk: dict[str, Any]) -> dict[int, str]:
    """İz başına çoğunluk rolü ("" = rol yok). tracks tablosunda `role` yoksa boş."""
    if "role" not in trk:
        return {}
    votes: dict[int, dict[str, int]] = {}
    for tid, role in zip(trk["track_id"], trk["role"]):
        if role:
            v = votes.setdefault(int(tid), {})
            v[role] = v.get(role, 0) + 1
    return {tid: max(v, key=v.get) for tid, v in votes.items()}


def drift_m(H_pred: np.ndarray, H_key: np.ndarray, image_pts: np.ndarray, step: float = 40.0) -> dict[str, float]:
    """İleri taşınmış H ile elle girilen H arasındaki fark (metre): anahtar kare noktalarının
    kapsadığı görüntü dikdörtgeninde ızgara noktaları iki H ile sahaya izdüşürülür."""
    (x0, y0), (x1, y1) = image_pts.min(0), image_pts.max(0)
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1, step), np.arange(y0, y1 + 1, step))
    g = np.c_[gx.ravel(), gy.ravel()]
    d = np.linalg.norm(project(np.linalg.inv(H_pred), g) - project(np.linalg.inv(H_key), g), axis=1)
    return {"median_m": round(float(np.median(d)), 2), "p90_m": round(float(np.percentile(d, 90)), 2),
            "max_m": round(float(d.max()), 2)}


def build_radar(run_dir: str | Path, points_file: str | Path, margin_m: float = 2.0,
                min_ratio: float = 0.5, exclude_officials: bool = True) -> dict[str, Any]:
    """Koşunun camera ve tracks tablolarından homography ve radar tablolarını yazar."""
    import yaml

    run_dir = Path(run_dir)
    cfg = yaml.safe_load(Path(points_file).read_text())
    keyframes = load_keyframes(cfg)
    keys, reproj, key_pts = {}, {}, {}
    for f, pts_ in keyframes:
        Hk = homography_from_points(pts_)
        img = np.array([p["image"] for p in pts_], float)
        keys[f], key_pts[f] = Hk, img
        reproj[f] = np.linalg.norm(project(Hk, np.array([p["pitch"] for p in pts_], float)) - img, axis=1)

    cam = read_run_table(run_dir, "camera")
    trk = read_run_table(run_dir, "tracks")
    by_frame: dict[int, list[int]] = {}
    for i, f in enumerate(trk["frame"]):
        by_frame.setdefault(f, []).append(i)

    order = np.argsort(cam["frame"])
    frames = [int(cam["frame"][k]) for k in order]
    t_of = {int(cam["frame"][k]): cam["t"][k] for k in order}
    A = {int(cam["frame"][k]): _affine3({c: cam[c][k] for c in ("a", "b", "tx", "c", "d", "ty")}) for k in order}
    reset = {int(cam["frame"][k]): bool(cam["reset"][k]) for k in order}
    Hs, arrived = chain_homographies(frames, A, reset, keys)

    homo_rows, radar_rows = [], []
    lost_at, seen = None, False
    for f in frames:
        t = t_of[f]
        H = Hs.get(f)
        if H is None:
            if seen and lost_at is None:
                lost_at = t       # kesme sonrası (sonraki anahtar kareye kadar) H bilinmez
            continue
        seen = True
        homo_rows.append({"t": t, "frame": f, **{f"h{i}{j}": float(H[i, j]) for i in range(3) for j in range(3)}})
        idx = by_frame.get(f, [])
        if idx:
            feet = np.array([[trk["foot_x"][i], trk["foot_y"][i]] for i in idx])
            xy = project(np.linalg.inv(H), feet)
            for i, (px, py) in zip(idx, xy):
                radar_rows.append({"t": t, "frame": f, "track_id": trk["track_id"][i],
                                   "px": float(px), "py": float(py)})
    excluded = (outside_officials(track_roles(trk), radar_rows, margin_m, min_ratio)
                if exclude_officials else [])
    for name, rows in (("homography", homo_rows), ("radar", radar_rows), ("excluded", excluded)):
        d = run_dir / name
        if not rows:
            for old in d.glob("part-*.parquet"):      # eski koşudan kalan tablo yeni sonucu bozmasın
                old.unlink()
            continue
        d.mkdir(exist_ok=True)
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), d / "part-00000.parquet")
    xy = np.array([[r["px"], r["py"]] for r in radar_rows]) if radar_rows else np.zeros((0, 2))
    inside = ((xy[:, 0] >= -2) & (xy[:, 0] <= L + 2) & (xy[:, 1] >= -2) & (xy[:, 1] <= W + 2)).mean() if len(xy) else 0.0
    summary = {"points_file": str(points_file), "points": len(cfg["points"]),
               "keyframes": [f for f, _ in keyframes],
               "reprojection_px": [round(float(v), 1) for v in reproj[keyframes[0][0]]],
               "keyframe_reprojection_px_max": {str(f): round(float(r.max()), 1) for f, r in reproj.items()},
               "drift_at_keyframes": {str(f): drift_m(H, keys[f], key_pts[f]) for f, H in arrived.items()},
               "frames_with_h": len(homo_rows), "lost_at_s": lost_at,
               "radar_rows": len(radar_rows), "inside_pitch_ratio": round(float(inside), 4),
               "excluded_officials": {"margin_m": margin_m, "min_ratio": min_ratio,
                                      "tracks": [e["track_id"] for e in excluded]}}
    (run_dir / "radar_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


class RadarView:
    """Önizleme karesine kuşbakışı radar (sağ alt köşe) ve sahaya izdüşen çizgiler."""

    def __init__(self, scale_px_per_m: float = 3.0, margin: int = 6) -> None:
        self.s = scale_px_per_m
        self.m = margin
        self.lines = pitch_lines()

    def draw_lines_on_frame(self, cv2, img, H: np.ndarray, sx: float, sy: float) -> None:
        """Homografiyle sahaya izdüşen çizgileri kareye çizer (doğruluğu gözle kontrol için)."""
        S = np.diag([1 / sx, 1 / sy, 1.0])
        Hw = S @ H
        for ln in self.lines:
            # Uzun çizgileri ara noktalarla böl (perspektifte düz kalır ama kırpma için güvenli)
            dense = np.vstack([np.linspace(a, b, 20) for a, b in zip(ln[:-1], ln[1:])])
            p = np.c_[dense, np.ones(len(dense))] @ Hw.T
            ok = p[:, 2] > 1e-6
            q = (p[ok, :2] / p[ok, 2:3]).astype(np.int32)
            if len(q) > 1:
                cv2.polylines(img, [q], False, (0, 230, 230), 1, cv2.LINE_AA)

    def draw_inset(self, cv2, img, rows: list[dict[str, Any]], team_of: dict[int, int]) -> None:
        from futbol.render import TEAM_COLORS

        s, m = self.s, self.m
        w, h = int(L * s) + 2 * m, int(W * s) + 2 * m
        H, Wimg = img.shape[:2]
        x0, y0 = Wimg - w - 10, H - h - 10
        roi = img[y0:y0 + h, x0:x0 + w]
        roi[:] = (roi * 0.25 + np.array([20, 90, 40]) * 0.75).astype(np.uint8)
        for ln in self.lines:
            q = (ln * s + m).astype(np.int32)
            cv2.polylines(roi, [q], False, (230, 230, 230), 1, cv2.LINE_AA)
        for r in rows:
            px, py = r["px"], r["py"]
            if not (-3 <= px <= L + 3 and -3 <= py <= W + 3):
                continue
            c = TEAM_COLORS.get(team_of.get(int(r["track_id"]), -1), TEAM_COLORS[-1])
            p = (int(px * s + m), int(py * s + m))
            cv2.circle(roi, p, 3, c, -1, cv2.LINE_AA)
            cv2.circle(roi, p, 3, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "radar (homografi PROTOTIP, tahmini 4+ nokta)", (x0, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Homografi prototipi: radar tablosu üret (modelsiz)")
    p.add_argument("run", type=Path)
    p.add_argument("--points", type=Path, required=True, help="configs/homography/<klip>.yaml")
    p.add_argument("--margin-m", type=float, default=2.0,
                   help="rolü hakem olan iz sahanın bu kadar dışındaysa elenir (varsayılan 2 m)")
    p.add_argument("--no-exclude-officials", action="store_true", help="saha dışı görevli elemeyi kapat")
    a = p.parse_args(argv)
    print(json.dumps(build_radar(a.run, a.points, margin_m=a.margin_m,
                                 exclude_officials=not a.no_exclude_officials), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
