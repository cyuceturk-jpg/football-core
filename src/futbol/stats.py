"""Radar (saha metre) üzerinden iz başına YAKLAŞIK koşu mesafesi, hız ve ısı haritası.

UYARI: Homografi şu an elle, tahmini noktalardan ve birikimli kamera dönüşümünden geliyor
(radar.py); metre değerleri YAKLAŞIKTIR, raporlarda ve görsellerde böyle etiketlenir.
Ayrıca "iz" bir oyuncu değildir: takip kopunca aynı oyuncu yeni bir ID alır (kimlik eşleştirmesi
yok). Oyuncu başına toplam için iz -> oyuncu eşleştirmesi gerekir (sonraki iş).

Mesafe yöntemi:
  1. Ayak noktası izdüşümü kare kare titrer (kutu alt kenarı 1-2 px oynar; uzak kenarda 1 px
     ~0,3-0,5 m). Ham adımların toplamı mesafeyi şişirir. Konum önce medyan (5 kare), sonra
     `smooth_s` (varsayılan 1,0 sn) merkezli hareketli ortalama ile yumuşatılır.
  2. Adım hızı `max_speed` (12 m/s, insan üst sınırının biraz üstü) üstündeyse adım sayılmaz
     (homografi sıçraması ya da kimlik değişimi).
  3. İzdeki boşluk (iz kayboldu, sonra aynı ID ile döndü) 0,5 sn'den uzunsa arası sayılmaz.

Isı haritası: 1 m'lik hücrelerde süre (sn), Gauss yumuşatma (sigma 1,5 m). Takım ısı haritası
kare başına takım (team_frames) ile toplanır.

Kullanım:
    futbol-stats runs/<koşu>            # player_stats.csv, heatmap_takim.png, heatmap_izler.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from futbol.io.sink import read_run_table
from futbol.names import player_names

from futbol.radar import L, W, pitch_lines


def smooth_track(t: np.ndarray, xy: np.ndarray, fps: float, smooth_s: float = 1.0) -> np.ndarray:
    """Medyan (5 kare) + merkezli hareketli ortalama. Kenarlarda pencere daralır."""
    from scipy.ndimage import median_filter

    n = len(xy)
    if n < 3:
        return xy.copy()
    out = np.c_[median_filter(xy[:, 0], size=min(5, n), mode="nearest"),
                median_filter(xy[:, 1], size=min(5, n), mode="nearest")]
    k = max(1, int(round(smooth_s * fps)))
    if k > 1:
        half = k // 2
        cs = np.vstack([np.zeros((1, 2)), np.cumsum(out, 0)])
        lo = np.clip(np.arange(n) - half, 0, n)
        hi = np.clip(np.arange(n) + half + 1, 0, n)
        out = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
    return out


def track_distance(t: np.ndarray, xy: np.ndarray, fps: float, smooth_s: float = 1.0,
                   max_speed: float = 12.0, max_gap_s: float = 0.5) -> dict[str, float]:
    """Bir izin yaklaşık mesafesi (m), süresi (sn) ve en yüksek yumuşatılmış hızı (m/s)."""
    o = np.argsort(t)
    t, xy = t[o], xy[o]
    # Boşluklarda izi parçalara böl; her parça ayrı yumuşatılır.
    breaks = np.where(np.diff(t) > max_gap_s)[0] + 1
    dist = dur = vmax = 0.0
    for seg_t, seg_xy in zip(np.split(t, breaks), np.split(xy, breaks)):
        if len(seg_t) < 2:
            continue
        s = smooth_track(seg_t, seg_xy, fps, smooth_s)
        step = np.linalg.norm(np.diff(s, axis=0), axis=1)
        dt = np.diff(seg_t)
        v = step / np.maximum(dt, 1e-6)
        ok = v <= max_speed
        dist += float(step[ok].sum())
        dur += float(seg_t[-1] - seg_t[0])
        if ok.any():
            vmax = max(vmax, float(v[ok].max()))
    return {"distance_m": dist, "duration_s": dur, "max_speed_ms": vmax}


def heatmap(xy: np.ndarray, weight: float, bins: float = 1.0, sigma_m: float = 1.5) -> np.ndarray:
    """Saha üzerinde süre ısı haritası (W/bins x L/bins), sn."""
    from scipy.ndimage import gaussian_filter

    h, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=[int(W / bins), int(L / bins)],
                             range=[[0, W], [0, L]])
    return gaussian_filter(h * weight, sigma_m / bins)


def _draw_heat(cv2, h: np.ndarray, title: str, px_per_m: int = 6) -> np.ndarray:
    """Isı haritasını saha çizgileriyle birlikte BGR görüntüye çevirir."""
    img = cv2.resize((255 * h / max(h.max(), 1e-9)).astype(np.uint8), (int(L * px_per_m), int(W * px_per_m)),
                     interpolation=cv2.INTER_CUBIC)
    col = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
    for ln in pitch_lines():
        cv2.polylines(col, [(ln * px_per_m).astype(np.int32)], False, (200, 200, 200), 1, cv2.LINE_AA)
    out = cv2.copyMakeBorder(col, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(out, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compute_stats(run_dir: str | Path, smooth_s: float = 1.0, min_track_s: float = 2.0,
                  images: bool = True) -> dict[str, Any]:
    import cv2

    run_dir = Path(run_dir)
    rep = json.loads((run_dir / "report.json").read_text())
    fps = rep["source"]["fps"]
    radar = read_run_table(run_dir, "radar")
    if radar is None:
        raise SystemExit("radar tablosu yok: önce futbol-radar çalıştırın")
    tf = read_run_table(run_dir, "team_frames")
    team_at = {(f, tid): tm for f, tid, tm in zip(tf["frame"], tf["track_id"], tf["team"])} if tf else {}

    tid = np.array(radar["track_id"])
    t = np.array(radar["t"])
    fr = np.array(radar["frame"])
    xy = np.c_[radar["px"], radar["py"]]
    inside = (xy[:, 0] >= -3) & (xy[:, 0] <= L + 3) & (xy[:, 1] >= -3) & (xy[:, 1] <= W + 3)
    from futbol.radar import excluded_track_ids

    inside &= ~np.isin(tid, list(excluded_track_ids(run_dir)))   # saha dışı görevliler (radar.py)

    names = player_names(run_dir)
    rows = []
    team_heat = {0: np.zeros((int(W), int(L))), 1: np.zeros((int(W), int(L)))}
    track_heats = []
    for i in np.unique(tid):
        m = (tid == i) & inside
        if m.sum() < 2:
            continue
        d = track_distance(t[m], xy[m], fps, smooth_s)
        # Çoğunluk yalnız takımı bilinen karelerden: renk çıkmayan karede (ör. sarı hakem forması
        # kısmen çim tonunda) takım satırı yoktur.
        teams = [tm for tm in (team_at.get((f, int(i)), -1) for f in fr[m]) if tm >= 0]
        vals, cnt = np.unique(teams, return_counts=True) if teams else (np.array([-1]), np.array([1]))
        team = int(vals[np.argmax(cnt)])
        if d["duration_s"] < min_track_s:
            continue
        rows.append({"track_id": int(i), "player": names.get(int(i), f"iz {int(i)}"), "team": {0: "A", 1: "B", 2: "diger", -1: "?"}[team],
                     "duration_s": round(d["duration_s"], 1),
                     "distance_m_approx": round(d["distance_m"], 1),
                     "avg_speed_kmh_approx": round(3.6 * d["distance_m"] / max(d["duration_s"], 1e-6), 1),
                     "max_speed_kmh_approx": round(3.6 * d["max_speed_ms"], 1)})
        h = heatmap(xy[m], 1.0 / fps)
        if team in team_heat:
            team_heat[team] += h
        track_heats.append((d["duration_s"], int(i), team, h))

    rows.sort(key=lambda r: (r["team"], -r["duration_s"]))
    with open(run_dir / "player_stats.csv", "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(rows[0].keys()) if rows else ["track_id"])
        w.writeheader()
        w.writerows(rows)

    if images and rows:
        top = [_draw_heat(cv2, team_heat[k], f"Takim {'AB'[k]} isi haritasi (YAKLASIK, homografi tahmini)")
               for k in (0, 1)]
        cv2.imwrite(str(run_dir / "heatmap_takim.png"), np.vstack(top))
        tiles = [_draw_heat(cv2, h, f"iz {i} ({'AB?'[tm] if tm in (0, 1) else 'diger'}), {dur:.0f} sn", 3)
                 for dur, i, tm, h in sorted(track_heats, reverse=True)[:12]]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(str(run_dir / "heatmap_izler.png"), grid)

    by_team: dict[str, list[float]] = {}
    for r in rows:
        if r["duration_s"] >= 20:
            by_team.setdefault(r["team"], []).append(r["distance_m_approx"] / r["duration_s"])
    summary = {"tracks": len(rows), "smooth_s": smooth_s,
               "m_per_s_median_by_team_tracks_20s_plus": {k: round(float(np.median(v)), 2) for k, v in by_team.items()},
               "note": "APPROXIMATE: homography estimate from hand-set points; a track is not a player"}
    (run_dir / "stats_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Radar üzerinden yaklaşık mesafe ve ısı haritası")
    p.add_argument("run", type=Path)
    p.add_argument("--smooth-s", type=float, default=1.0)
    a = p.parse_args(argv)
    print(json.dumps(compute_stats(a.run, a.smooth_s), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
