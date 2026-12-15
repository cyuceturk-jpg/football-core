"""Maç raporu iskeleti: bir koşudan tek dosyalık, dış bağımlılıksız, PDF'e yazdırılabilir HTML.

İçerik: klip bilgisi, takım karşılaştırması (top sahipliği, pas), oyuncu (iz) tablosu, saha radarından
bir kare, takım ısı haritaları ve "bilinen sınırlar" kutusu. Tüm sayılar koşu tablolarından hesaplanır;
radar/pas yoksa üretilir (homografi noktaları `configs/homography/<klip>.yaml`).

Metinler `TEXT` sözlüğünde tek yerde (TR/EN). HTML iki dili birlikte taşır, sağ üstteki düğme dili
değiştirir (JS yoksa varsayılan dil görünür; yazdırma görünen dili basar).

Kullanım:
    futbol-report my_clip                        # klibin en yeni koşusu -> runs/<koşu>/match_report.html
    futbol-report runs/<koşu> --lang en --measured measured.json   # accuracy json optional
UYARI: veri yayın görüntüsünden (yalnız Ar-Ge); metre değerleri YAKLAŞIKTIR, "iz" bir oyuncu değildir.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from futbol.io.sink import read_run_table
from futbol.names import player_names
from futbol.radar import L, W, excluded_track_ids, pitch_lines, project
from futbol.stats import heatmap, smooth_track, track_distance

SPRINT_MS = 7.0        # 25,2 km/s
SPRINT_MIN_S = 1.0
MIN_TRACK_S = 10.0     # tabloya girecek en kısa iz
ACCENT = {0: "#2f6fdb", 1: "#d9480f"}
TEAM_ID = {0: "A", 1: "B"}

MEASURED_KEYS = ("ball_wrong", "ball_total", "ball_found")


def load_measured(path: Path | None) -> dict[str, int] | None:
    """Reads accuracy numbers from a json file ({"ball_wrong", "ball_total", "ball_found"}); None if absent or incomplete."""
    if path is None or not Path(path).exists():
        return None
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: int(m[k]) for k in MEASURED_KEYS} if all(k in m for k in MEASURED_KEYS) and m["ball_total"] > 0 else None

# Labels that get the "experimental" badge when ReportOptions.experimental is set.
EXPERIMENTAL_KEYS = ("possession", "passes", "short", "long", "lost", "sprints",
                     "col_sprint", "col_pass", "col_recv", "col_lost")


@dataclass(frozen=True)
class ReportOptions:
    """Optional report behaviour. The defaults reproduce the broadcast report exactly.

    experimental   badge on the pass / possession / sprint labels
    source_note    attribution text shown above the limits (URLs become links); None = no box
    speed_fn       (t, xy, fps) -> {"distance_m", "duration_s", "max_speed_ms"}; default stats.track_distance
    sprint_fn      (t, xy, fps) -> (count, metres); default _sprints (uses sprint_ms / sprint_min_s)
    sprint_ms      sprint speed threshold in m/s (also printed in the sprint definition)
    sprint_min_s   minimum sprint duration in seconds
    ball_to_pitch  (x, y) of the ball in image pixels -> (px, py) in pitch metres; used for the radar ball
                   dot when the run has no per-frame homography table (fixed camera)
    texts          per-language overrides of TEXT entries, e.g. {"en": {"title": "..."}}
    extra_limits   (tr, en) pairs appended to the limitations list
    """
    experimental: bool = False
    source_note: str | None = None
    speed_fn: Callable[[np.ndarray, np.ndarray, float], dict[str, float]] | None = None
    sprint_fn: Callable[[np.ndarray, np.ndarray, float], tuple[int, float]] | None = None
    sprint_ms: float = SPRINT_MS
    sprint_min_s: float = SPRINT_MIN_S
    ball_to_pitch: Callable[[float, float], tuple[float, float]] | None = None
    texts: dict[str, dict[str, str]] | None = None
    extra_limits: tuple[tuple[str, str], ...] = ()


# --------------------------------------------------------------------------------------- metinler
TEXT: dict[str, dict[str, str]] = {
    "tr": {
        "title": "Maç Raporu (iskelet)",
        "subtitle": "Tek kamera yayın görüntüsünden otomatik analiz",
        "badge": "Ar-Ge, kamu dışı",
        "clip": "Klip", "duration": "Süre", "resolution": "Çözünürlük", "model": "Model",
        "generated": "Üretim",
        "sec_teams": "Takım karşılaştırması", "sec_players": "Oyuncu (iz) tablosu",
        "sec_radar": "Saha radarı", "sec_heat": "Isı haritaları", "sec_limits": "Bilinen sınırlar",
        "possession": "Top sahipliği", "passes": "Pas (isabetli)", "short": "Kısa pas", "long": "Uzun pas",
        "lost": "Top kaybı", "distance": "Toplam mesafe (≈)", "sprints": "Sprint",
        "team": "Takım", "team_n": "Takım {n}",
        "col_player": "Oyuncu (iz)", "col_dist": "Mesafe (m)", "col_time": "Süre (sn)",
        "col_avg": "Ort. hız (km/s)", "col_max": "En yüksek (km/s)", "col_sprint": "Sprint",
        "col_pass": "Pas ver.", "col_recv": "Pas al.", "col_lost": "Kayıp",
        "poss_cov": "Topun sahibi bilinen kare: %{cov} ({n} kare)",
        "radar_cap": "{t} sn: oyuncular (forma rengi; gri: hakem/kaleci) ve top (turuncu, görüntü izdüşümü ≈)",
        "heat_cap": "Takım {t}: konum süresi (sn), 1 m hücre, ≈",
        "table_note": "{shown} iz gösteriliyor (≥ {min} sn). Hakem ve kaleci ('diğer') {other} iz tabloda yok. "
                      "Mesafe ve hız kamera hareketi + elle girilen homografiye dayanır (yaklaşık).",
        "sprint_def": "Sprint: ≥ {v} km/s ve ≥ {s} sn.",
        "lim_ball_none": "Top: doğruluk ölçülmedi (ölçüm dosyası verilmedi). Pas ve sahiplik topun görülmediği anlarda eksik kalır.",
        "lim_ball": "Top: hattın seçtiği top, {n} etiketli karede %{wrong} yanlış ({w}/{n}); {f}/{n} doğru, kalanı boş. "
                    "Pas ve sahiplik topun görülmediği anlarda eksik kalır.",
        "lim_h": "Homografi (saha metresi): kamera hareketiyle taşınan, elle girilen noktalar. Anahtar karelerde "
                 "kayma medyan {med} m, en çok {mx} m. Mesafe ve ısı haritası yaklaşıktır.",
        "lim_track": "İz bir oyuncu değildir: takip kopunca aynı oyuncu yeni numara alır; forma numarası okunmuyor.",
        "lim_team": "Takım ayrımı forma renginden; uzak oyuncularda gölge/ışık hatası olabilir. Kaleci ve hakem 'diğer'.",
        "lim_pass": "Pas tespiti deneysel (sahiplik değişimi); havadaki uzun paslar ve kısa dokunuşlar kaçabilir.",
        "lim_data": "Bu rapor yalnız Ar-Ge içindir: yayın görüntüsü ve eğitim verisi lisansı ticari kullanıma açık değildir.",
        "lim_gt": "Doğruluk ölçümü 40 elle etiketli karede yapıldı; başka maça genellenemez.",
        "experimental": "deneysel", "sec_source": "Kaynak",
        "none": "—", "lang": "EN",
    },
    "en": {
        "title": "Match Report (skeleton)",
        "subtitle": "Automatic analysis from single-camera broadcast footage",
        "badge": "R&D, not public",
        "clip": "Clip", "duration": "Duration", "resolution": "Resolution", "model": "Model",
        "generated": "Generated",
        "sec_teams": "Team comparison", "sec_players": "Player (track) table",
        "sec_radar": "Pitch radar", "sec_heat": "Heat maps", "sec_limits": "Known limitations",
        "possession": "Possession", "passes": "Passes (completed)", "short": "Short passes", "long": "Long passes",
        "lost": "Turnovers", "distance": "Total distance (≈)", "sprints": "Sprints",
        "team": "Team", "team_n": "Team {n}",
        "col_player": "Player (track)", "col_dist": "Distance (m)", "col_time": "Time (s)",
        "col_avg": "Avg speed (km/h)", "col_max": "Top speed (km/h)", "col_sprint": "Sprints",
        "col_pass": "Passes", "col_recv": "Received", "col_lost": "Lost",
        "poss_cov": "Frames with a known ball owner: {cov}% ({n} frames)",
        "radar_cap": "{t} s: players (kit colour; grey: referee/goalkeeper) and ball (orange, image projection ≈)",
        "heat_cap": "Team {t}: time spent (s), 1 m cells, ≈",
        "table_note": "{shown} tracks shown (≥ {min} s). {other} referee/goalkeeper ('other') tracks are not listed. "
                      "Distance and speed rely on camera motion plus hand-set homography (approximate).",
        "sprint_def": "Sprint: ≥ {v} km/h for ≥ {s} s.",
        "lim_ball_none": "Ball: accuracy not measured (no measurement file given). Passes and possession are missing when the ball is not seen.",
        "lim_ball": "Ball: pipeline ball is wrong in {wrong}% of {n} labelled frames ({w}/{n}); {f}/{n} correct, the rest empty. "
                    "Passes and possession are missing when the ball is not seen.",
        "lim_h": "Homography (pitch metres): hand-set points carried along by camera motion. At keyframes the drift "
                 "is {med} m median, {mx} m max. Distance and heat maps are approximate.",
        "lim_track": "A track is not a player: when tracking breaks the same player gets a new number; shirt numbers are not read.",
        "lim_team": "Teams come from kit colour; far players can be wrong under shadow/light shifts. Goalkeeper and referee are 'other'.",
        "lim_pass": "Pass detection is experimental (possession change); long aerial passes and quick touches can be missed.",
        "lim_data": "R&D use only: broadcast footage and training-data licences do not allow commercial use.",
        "lim_gt": "Accuracy was measured on 40 hand-labelled frames; it does not generalise to other matches.",
        "experimental": "experimental", "sec_source": "Source",
        "none": "—", "lang": "TR",
    },
}
LANGS = ("tr", "en")


def num(v: float | None, d: int = 0, lang: str = "tr") -> str:
    if v is None:
        return TEXT[lang]["none"]
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if lang == "tr" else s


def bi(fn) -> str:
    """fn(lang) -> metin; iki dil için <span> çifti."""
    return "".join(f'<span class="{lg}">{html.escape(str(fn(lg)))}</span>' for lg in LANGS)


def T(key: str, texts: dict[str, dict[str, str]] | None = None, **kw: Any) -> str:
    """Both-language span pair for TEXT[key]; `texts` replaces the table (see merged_texts)."""
    table = texts or TEXT

    def one(lg: str) -> str:
        args = {k: (num(v, 1 if isinstance(v, float) else 0, lg) if isinstance(v, (int, float)) else v)
                for k, v in kw.items()}
        return table[lg][key].format(**args)
    return bi(one)


_T = T


def merged_texts(options: ReportOptions | None) -> dict[str, dict[str, str]]:
    """TEXT with the per-language overrides of `options` applied (TEXT itself is never modified)."""
    over = (options.texts if options else None) or {}
    return {lg: {**TEXT[lg], **over.get(lg, {})} for lg in LANGS}


def linkify(text: str) -> str:
    """HTML-escape plain text and turn http(s) URLs into links."""
    return re.sub(r"(https?://[^\s<]*[^\s<.,;:)])", r'<a href="\1">\1</a>', html.escape(text, quote=False))


# ------------------------------------------------------------------------------------------ veri
def find_run(arg: str, runs_dir: Path = Path("runs")) -> Path:
    p = Path(arg)
    if p.is_dir() and (p / "report.json").exists():
        return p
    cands = [d for d in runs_dir.glob(f"{p.stem}-*") if (d / "report.json").exists() and (d / "team_frames").exists()]
    if not cands:
        raise SystemExit(f"koşu bulunamadı: {arg} (runs/{p.stem}-* ve team_frames tablosu aranıyor)")
    return max(cands, key=lambda d: d.name)


def ensure_analysis(run: Path, points: Path | None) -> None:
    """Radar, pas ve istatistik tablolarını üretir (her seferinde; hepsi saniyeler sürer)."""
    from futbol.passes import detect_passes, write_passes
    from futbol.radar import build_radar

    rep = json.loads((run / "report.json").read_text())
    stem = Path(rep["video"]).stem
    pts = points or Path("configs/homography") / f"{stem}.yaml"
    if not pts.exists():
        raise SystemExit(f"homografi noktaları yok: {pts}")
    build_radar(run, pts)
    write_passes(run, detect_passes(run))


def team_colors(run: Path) -> dict[int, str]:
    """Takım başına forma rengi (appearance Lab medyanı -> #rrggbb)."""
    import cv2

    tf = read_run_table(run, "team_frames")
    ap = read_run_table(run, "appearance")
    at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
    cols: dict[int, list] = {0: [], 1: []}
    for f, i, lum, a, b in zip(ap["frame"], ap["track_id"], ap["L"], ap["a"], ap["b"]):
        t = at.get((f, i))
        if t in cols:
            cols[t].append((lum, a, b))
    out = {}
    for t, v in cols.items():
        lab = np.median(np.array(v), 0).astype(np.uint8).reshape(1, 1, 3) if v else np.array([[[128, 128, 128]]], np.uint8)
        r, g, b = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0]
        out[t] = f"#{int(r):02x}{int(g):02x}{int(b):02x}"
    return out


def collect(run: Path, options: ReportOptions | None = None) -> dict[str, Any]:
    opt = options or ReportOptions()
    speed_fn = opt.speed_fn or track_distance
    sprint_fn = opt.sprint_fn or (lambda t, xy, fps: _sprints(t, xy, fps, opt.sprint_ms, opt.sprint_min_s))
    rep = json.loads((run / "report.json").read_text())
    fps = rep["source"]["fps"]
    radar = read_run_table(run, "radar")
    tf = read_run_table(run, "team_frames")
    trk = read_run_table(run, "tracks")
    ball = read_run_table(run, "ball")
    excluded = excluded_track_ids(run)
    names = player_names(run)

    votes: dict[int, list[int]] = {}
    for i, t in zip(tf["track_id"], tf["team"]):
        votes.setdefault(int(i), []).append(int(t))
    team_of = {i: int(np.bincount(v).argmax()) for i, v in votes.items()}
    team_at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}

    # --- top sahipliği (A/B), sahibi bilinen karelerden
    own = {0: 0, 1: 0}
    n_ball = len(ball["frame"]) if ball else 0
    for f, o, s in zip(ball["frame"], ball["owner"], ball["suspicious"]) if ball else []:
        if o >= 0 and not s:
            t = team_at.get((f, int(o)), team_of.get(int(o)))
            if t in own:
                own[t] += 1
    known = sum(own.values())
    n_frames = int(rep["frames"])

    # --- paslar
    passes = json.loads(json.dumps(_read_passes(run)))
    by_team = {t: {"ok": 0, "short": 0, "long": 0, "lost": 0} for t in (0, 1)}
    given: dict[int, list[int]] = {}
    for e in passes:
        t = {"A": 0, "B": 1}.get(e["from_team"])
        if t is None:
            continue
        if e["result"] == "isabetli_pas":
            by_team[t]["ok"] += 1
            by_team[t]["short" if e["length"] != "uzun" else "long"] += 1
            given.setdefault(int(e["from_track"]), [0, 0, 0])[0] += 1
            given.setdefault(int(e["to_track"]), [0, 0, 0])[1] += 1
        elif e["result"] == "top_kaybi":
            by_team[t]["lost"] += 1
            given.setdefault(int(e["from_track"]), [0, 0, 0])[2] += 1

    # --- iz başına mesafe, hız, sprint
    tid = np.array(radar["track_id"])
    tt = np.array(radar["t"])
    xy = np.c_[radar["px"], radar["py"]]
    inside = (xy[:, 0] >= -3) & (xy[:, 0] <= L + 3) & (xy[:, 1] >= -3) & (xy[:, 1] <= W + 3)
    inside &= ~np.isin(tid, list(excluded))
    rows, heat = [], {0: np.zeros((int(W), int(L))), 1: np.zeros((int(W), int(L)))}
    other = 0
    for i in np.unique(tid):
        m = (tid == i) & inside
        if m.sum() < 2:
            continue
        d = speed_fn(tt[m], xy[m], fps)
        if d["duration_s"] < MIN_TRACK_S:
            continue
        team = team_of.get(int(i), -1)
        if team not in (0, 1):
            other += 1
            continue
        heat[team] += heatmap(xy[m], 1.0 / fps)
        o = np.argsort(tt[m])
        sprints, sprint_m = sprint_fn(tt[m][o], xy[m][o], fps)
        g = given.get(int(i), [0, 0, 0])
        rows.append({"track": int(i), "name": names.get(int(i), f"iz {int(i)}"), "team": team,
                     "dist": d["distance_m"], "dur": d["duration_s"],
                     "avg": 3.6 * d["distance_m"] / max(d["duration_s"], 1e-6), "vmax": 3.6 * d["max_speed_ms"],
                     "sprints": sprints, "sprint_m": sprint_m, "given": g[0], "recv": g[1], "lost": g[2]})
    rows.sort(key=lambda r: (r["team"], -r["dur"]))

    rs = {}
    if (run / "radar_summary.json").exists():
        rs = json.loads((run / "radar_summary.json").read_text())
    drifts = [v for v in rs.get("drift_at_keyframes", {}).values()]
    return {"rep": rep, "fps": fps, "own": own, "known": known, "n_ball": n_ball, "n_frames": n_frames,
            "by_team": by_team, "rows": rows, "heat": heat, "other": other, "colors": team_colors(run),
            "drift_med": float(np.median([d["median_m"] for d in drifts])) if drifts else None,
            "drift_max": float(max(d["max_m"] for d in drifts)) if drifts else None,
            "radar": radar, "tf": tf, "ball": ball, "team_of": team_of, "excluded": excluded,
            "tracks": trk}


def _read_passes(run: Path) -> list[dict[str, Any]]:
    import csv

    f = run / "passes.csv"
    if not f.exists():
        return []
    with open(f) as fh:
        return list(csv.DictReader(fh))


def _sprints(t: np.ndarray, xy: np.ndarray, fps: float, sprint_ms: float = SPRINT_MS,
             sprint_min_s: float = SPRINT_MIN_S) -> tuple[int, float]:
    """Yumuşatılmış hızı sprint_ms üstünde, en az sprint_min_s süren bölümler: (sayı, mesafe m)."""
    if len(t) < 3:
        return 0, 0.0
    s = smooth_track(t, xy, fps, 1.0)
    step = np.linalg.norm(np.diff(s, axis=0), axis=1)
    v = step / np.maximum(np.diff(t), 1e-6)
    fast = (v >= sprint_ms) & (v <= 12.0)
    n, dist, start = 0, 0.0, None
    for k in range(len(fast) + 1):
        if k < len(fast) and fast[k]:
            start = k if start is None else start
        elif start is not None:
            if t[k] - t[start] >= sprint_min_s:
                n += 1
                dist += float(step[start:k].sum())
            start = None
    return n, dist


# ------------------------------------------------------------------------------------ görseller
def _pitch_svg_lines() -> str:
    out = []
    for ln in pitch_lines():
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in ln)
        out.append(f'<polyline points="{pts}" />')
    return "".join(out)


def radar_svg(d: dict[str, Any], run: Path,
              ball_to_pitch: Callable[[float, float], tuple[float, float]] | None = None) -> tuple[str, float]:
    """Orta kareye yakın, en çok oyuncunun göründüğü kare için kuşbakışı SVG."""
    radar, tf, ball = d["radar"], d["tf"], d["ball"]
    fps = d["fps"]
    by_f: dict[int, list[int]] = {}
    for k, f in enumerate(radar["frame"]):
        if radar["track_id"][k] not in d["excluded"]:
            by_f.setdefault(int(f), []).append(k)
    mid = d["n_frames"] / 2
    cand = [f for f in by_f if abs(f - mid) < 2.5 * fps]
    f0 = max(cand or by_f, key=lambda f: (len(by_f[f]), -abs(f - mid)))
    at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}
    dots = []
    for k in by_f[f0]:
        i = int(radar["track_id"][k])
        px, py = radar["px"][k], radar["py"][k]
        if not (-3 <= px <= L + 3 and -3 <= py <= W + 3):
            continue
        t = at.get((f0, i), d["team_of"].get(i, 2))
        col = d["colors"].get(t, "#9aa3ad")
        dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.25" fill="{col}" stroke="#1f2933" stroke-width=".35"/>')
    # top: görüntü noktasını homografiyle sahaya izdüşür
    hom = read_run_table(run, "homography")
    bx = None
    if ball_to_pitch is not None and ball:
        # fixed camera: no per-frame homography; project through the supplied model, detected balls only
        for k, f in enumerate(ball["frame"]):
            if abs(int(f) - f0) <= 2 and not ball["suspicious"][k] and ball["source"][k] == "detected":
                p = ball_to_pitch(ball["x"][k], ball["y"][k])
                if -3 <= p[0] <= L + 3 and -3 <= p[1] <= W + 3:
                    bx = p
                break
    elif hom and ball:
        hrow = {int(f): k for k, f in enumerate(hom["frame"])}
        for k, f in enumerate(ball["frame"]):
            if abs(int(f) - f0) <= 2 and int(f) in hrow and not ball["suspicious"][k]:
                h = hrow[int(f)]
                H = np.array([[hom[f"h{i}{j}"][h] for j in range(3)] for i in range(3)])
                p = project(np.linalg.inv(H), np.array([[ball["x"][k], ball["y"][k]]]))[0]
                if -3 <= p[0] <= L + 3 and -3 <= p[1] <= W + 3:
                    bx = p
                break
    if bx is not None:
        dots.append(f'<circle cx="{bx[0]:.1f}" cy="{bx[1]:.1f}" r=".95" fill="#f08c00" stroke="#1f2933" stroke-width=".3"/>')
    svg = (f'<svg viewBox="-3 -3 {L + 6} {W + 6}" class="radar" role="img" aria-label="radar">'
           f'<rect x="-3" y="-3" width="{L + 6}" height="{W + 6}" rx="1.5" fill="#eef3ec"/>'
           f'<g fill="none" stroke="#8a978a" stroke-width=".35">{_pitch_svg_lines()}</g>{"".join(dots)}</svg>')
    return svg, f0 / fps


def heat_png(h: np.ndarray, color: str, px_per_m: int = 5) -> str:
    """Açık temada ısı haritası: beyaz -> takım rengi; saha çizgileri gri. Base64 PNG."""
    import cv2

    hh = cv2.resize(h / max(h.max(), 1e-9), (int(L * px_per_m), int(W * px_per_m)), interpolation=cv2.INTER_CUBIC)
    a = np.clip(hh, 0, 1) ** 0.6
    base = np.array([238, 243, 236], float)
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    img = base[None, None, :] * (1 - a[..., None]) + np.array(rgb, float)[None, None, :] * a[..., None]
    img = img.astype(np.uint8)
    for ln in pitch_lines():
        cv2.polylines(img, [(ln * px_per_m).astype(np.int32)], False, (150, 160, 150), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# --------------------------------------------------------------------------------------- HTML
EXP_CSS = (".exp{display:inline-block;font-size:9px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;"
           "border:1px solid #f0c36d;background:#fff7e6;color:#8a5a00;border-radius:99px;padding:0 6px;margin-left:4px;vertical-align:middle}")

CSS = """
:root{--ink:#1f2933;--mute:#616e7c;--line:#e4e7eb;--bg:#f7f8fa;--card:#fff;--a:#2f6fdb;--b:#d9480f;--warn:#fff7e6;--warnl:#f0c36d}
*{box-sizing:border-box}html{-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
html[lang=tr] .en,html[lang=en] .tr{display:none}
.page{max-width:1120px;margin:18px auto;padding:20px 24px;background:#fff;border:1px solid var(--line);border-radius:10px}
header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;border-bottom:2px solid var(--ink);padding-bottom:10px;margin-bottom:12px}
h1{font-size:22px;margin:0 0 2px;letter-spacing:-.01em}.sub{color:var(--mute);margin:0}
.badge{display:inline-block;font-size:10.5px;font-weight:600;border:1px solid var(--warnl);background:var(--warn);color:#8a5a00;border-radius:99px;padding:2px 9px;margin-left:8px;vertical-align:middle}
.meta{display:grid;grid-template-columns:repeat(5,auto);gap:4px 18px;font-size:12px;color:var(--mute);margin-top:6px}
.meta b{display:block;color:var(--ink);font-size:13px;font-weight:600}
button#lang{font:600 12px inherit;border:1px solid var(--line);background:#fff;border-radius:6px;padding:4px 10px;cursor:pointer;color:var(--ink)}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:var(--mute);margin:0 0 8px;font-weight:700}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:stretch}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;break-inside:avoid}
.grid+section{margin-top:14px}
.teams{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.tcard{border-radius:8px;padding:8px 10px;border:1px solid var(--line)}
.tcard h3{margin:0 0 6px;font-size:13px;display:flex;align-items:center;gap:6px}
.sw{width:12px;height:12px;border-radius:50%;border:1px solid #1f2933;display:inline-block}
.kpi{display:flex;justify-content:space-between;padding:2.5px 0;border-bottom:1px dashed var(--line)}.kpi:last-child{border:0}
.kpi span:last-child{font-weight:700;font-variant-numeric:tabular-nums}
.bar{display:flex;height:22px;border-radius:5px;overflow:hidden;margin:2px 0 4px;font-size:11.5px;font-weight:700;color:#fff}
.bar div{display:flex;align-items:center;justify-content:center;min-width:0}
.cap{color:var(--mute);font-size:11px;margin:4px 0 0}
table{width:100%;border-collapse:collapse;font-size:11.5px;font-variant-numeric:tabular-nums}
th{text-align:right;color:var(--mute);font-weight:600;padding:3px 5px;border-bottom:1.5px solid var(--ink);font-size:10.5px}
td{text-align:right;padding:2.5px 5px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left;white-space:nowrap}
tr.team td{background:#f2f4f7;font-weight:700;text-align:left}
svg.radar,img.heat{width:100%;display:block;border-radius:6px}
.heats{display:grid;grid-template-columns:1fr;gap:10px}
.limits{background:var(--warn);border:1px solid var(--warnl)}
.limits ul{margin:0;padding-left:18px;columns:2;column-gap:28px}.limits li{margin:0 0 4px;break-inside:avoid}
footer{color:var(--mute);font-size:10.5px;margin-top:4px}
@page{size:A4 portrait;margin:6mm}
@media print{body{background:#fff}.page{margin:0;border:0;padding:0;width:1060px;max-width:none;zoom:.67}button#lang{display:none}
td,th{padding:1.5px 5px}.limits ul{columns:2}}
"""


def render(d: dict[str, Any], run: Path, default_lang: str, clip: str, measured: dict[str, int] | None = None,
           options: ReportOptions | None = None) -> str:
    opt = options or ReportOptions()
    texts = merged_texts(opt)

    def T(key: str, **kw: Any) -> str:           # text lookup that honours opt.texts
        return _T(key, texts=texts, **kw)

    def lab(key: str) -> str:                    # label, with the "experimental" badge where requested
        badge = f' <span class="exp">{T("experimental")}</span>' if opt.experimental and key in EXPERIMENTAL_KEYS else ""
        return T(key) + badge

    rep, rows = d["rep"], d["rows"]
    src = rep["source"]
    wts = rep.get("config", {}).get("detector", {}).get("weights")
    model = f"RF-DETR Small ({Path(wts).parent.name})" if wts else "RF-DETR Small (COCO)"
    own, known = d["own"], d["known"]
    pa = 100 * own[0] / known if known else 0.0
    cov = 100 * known / max(d["n_ball"], 1) if d["n_ball"] else 0.0
    cov_frames = 100 * known / max(d["n_frames"], 1)
    team_name = {t: bi(lambda lg, t=t: texts[lg]["team_n"].format(n=TEAM_ID[t])) for t in (0, 1)}
    # forma rengi adı (Türkçe, names.py ile aynı kaynak): "Beyaz Player1" -> "Beyaz"
    pn = {t: next((r["name"].split(" Player")[0] for r in rows if r["team"] == t), "") for t in (0, 1)}

    def tcard(t: int) -> str:
        b = d["by_team"][t]
        tr = [r for r in rows if r["team"] == t]
        dist = sum(r["dist"] for r in tr)
        spr = sum(r["sprints"] for r in tr)
        pp = 100 * own[t] / known if known else 0
        kp = [("possession", f"%{num(pp, 0, 'tr')}", f"{num(pp, 0, 'en')}%"),
              ("passes", str(b["ok"]), str(b["ok"])), ("short", str(b["short"]), str(b["short"])),
              ("long", str(b["long"]), str(b["long"])), ("lost", str(b["lost"]), str(b["lost"])),
              ("distance", f"{num(dist / 1000, 1, 'tr')} km", f"{num(dist / 1000, 1, 'en')} km"),
              ("sprints", str(spr), str(spr))]
        lines = "".join(
            f'<div class="kpi"><span>{lab(k)}</span><span><span class="tr">{a}</span><span class="en">{e}</span></span></div>'
            for k, a, e in kp)
        return (f'<div class="tcard" style="border-top:3px solid {ACCENT[t]}"><h3><span class="sw" style="background:{d["colors"][t]}"></span>'
                f'{team_name[t]} <span class="cap" style="margin:0">{html.escape(pn[t])}</span></h3>{lines}</div>')

    def pct(v: float) -> str:
        return f'<span class="tr">%{v:.0f}</span><span class="en">{v:.0f}%</span>'

    bar = (f'<div class="bar" role="img" aria-label="possession"><div style="width:{pa:.1f}%;background:{ACCENT[0]}">{pct(pa) if pa >= 8 else ""}</div>'
           f'<div style="width:{100 - pa:.1f}%;background:{ACCENT[1]}">{pct(100 - pa) if 100 - pa >= 8 else ""}</div></div>')

    body_rows, cur = [], None
    for r in rows:
        if r["team"] != cur:
            cur = r["team"]
            body_rows.append(f'<tr class="team"><td colspan="9"><span class="sw" style="background:{d["colors"][cur]}"></span> {team_name[cur]}</td></tr>')
        cells = [html.escape(r["name"]), bi(lambda lg, v=r["dist"]: num(v, 0, lg)), bi(lambda lg, v=r["dur"]: num(v, 0, lg)),
                 bi(lambda lg, v=r["avg"]: num(v, 1, lg)), bi(lambda lg, v=r["vmax"]: num(v, 1, lg)),
                 str(r["sprints"]), str(r["given"]), str(r["recv"]), str(r["lost"])]
        body_rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    heads = ["col_player", "col_dist", "col_time", "col_avg", "col_max", "col_sprint", "col_pass", "col_recv", "col_lost"]
    table = ('<table><thead><tr>' + "".join(f"<th>{lab(h)}</th>" for h in heads) + "</tr></thead><tbody>"
             + "".join(body_rows) + "</tbody></table>")

    radar, t_radar = radar_svg(d, run, opt.ball_to_pitch)
    heats = "".join(
        f'<figure style="margin:0"><img class="heat" alt="heat" src="{heat_png(d["heat"][t], ACCENT[t])}"/>'
        f'<figcaption class="cap">{T("heat_cap", t=TEAM_ID[t])}</figcaption></figure>' for t in (0, 1))

    m = measured
    ball_limit = (T("lim_ball", wrong=round(100 * m["ball_wrong"] / m["ball_total"]), w=m["ball_wrong"], n=m["ball_total"], f=m["ball_found"])
                  if m else T("lim_ball_none"))
    limits = [ball_limit,
              (T("lim_h", med=d["drift_med"], mx=d["drift_max"]) if d["drift_med"] is not None else ""),
              T("lim_track"), T("lim_team"), T("lim_pass"), (T("lim_gt") if m else ""), T("lim_data"),
              *[bi(lambda lg, e=e: e[0 if lg == "tr" else 1]) for e in opt.extra_limits]]
    dur = rep.get("video_s", d["n_frames"] / d["fps"])
    meta = [("clip", clip), ("duration", f"{dur:.0f} s"), ("resolution", f'{src["width"]}×{src["height"]} @ {src["fps"]:.0f}'),
            ("model", model), ("generated", __import__("time").strftime("%Y-%m-%d"))]
    meta_html = "".join(f"<div>{T(k)}<b>{html.escape(v)}</b></div>" for k, v in meta)
    source_box = (f'<section class="source"><h2>{T("sec_source")}</h2><p style="margin:0">{linkify(opt.source_note)}</p></section>'
                  if opt.source_note else "")
    i18n_json = json.dumps({lg: TEXT[lg]["lang"] for lg in LANGS})
    return f"""<!DOCTYPE html>
<html lang="{default_lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(clip)} · {html.escape(texts[default_lang]["title"])}</title><style>{CSS}{EXP_CSS if opt.experimental else ""}</style></head><body><div class="page">
<header><div><h1>{T("title")}<span class="badge">{T("badge")}</span></h1><p class="sub">{T("subtitle")}</p>
<div class="meta">{meta_html}</div></div><button id="lang" type="button" onclick="var h=document.documentElement;h.lang=h.lang=='tr'?'en':'tr';this.textContent=({i18n_json})[h.lang]">{texts[default_lang]["lang"]}</button></header>
<div class="grid">
<section><h2>{T("sec_teams")}</h2>{bar}<div class="teams">{tcard(0)}{tcard(1)}</div>
<p class="cap">{T("poss_cov", cov=round(cov_frames), n=known)}</p></section>
<section><h2>{T("sec_radar")}</h2>{radar}<p class="cap">{T("radar_cap", t=round(t_radar, 1))}</p></section>
<section><h2>{T("sec_players")}</h2>{table}<p class="cap">{T("table_note", shown=len(rows), min=int(MIN_TRACK_S), other=d["other"])} {T("sprint_def", v=round(opt.sprint_ms * 3.6, 1), s=opt.sprint_min_s)}</p></section>
<section><h2>{T("sec_heat")}</h2><div class="heats">{heats}</div></section>
</div>
{source_box}<section class="limits"><h2>{T("sec_limits")}</h2><ul>{"".join(f"<li>{x}</li>" for x in limits if x)}</ul></section>
<footer>futbol-report · {html.escape(run.name)}</footer></div></body></html>"""


def build_report(run: Path, out: Path | None = None, lang: str = "tr", points: Path | None = None,
                 measured: Path | None = None, options: ReportOptions | None = None) -> Path:
    ensure_analysis(run, points)
    d = collect(run, options)
    clip = Path(d["rep"]["video"]).stem
    out = out or run / "match_report.html"
    out.write_text(render(d, run, lang, clip, load_measured(measured), options), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Tek sayfalık HTML maç raporu (TR/EN)")
    p.add_argument("clip", help="klip adı (ör. my_clip) ya da koşu klasörü")
    p.add_argument("--lang", choices=LANGS, default="tr")
    p.add_argument("--out", type=Path)
    p.add_argument("--points", type=Path, help="homografi noktaları (varsayılan configs/homography/<klip>.yaml)")
    p.add_argument("--measured", type=Path, help='json with {"ball_wrong", "ball_total", "ball_found"}; omitted: "not measured"')
    a = p.parse_args(argv)
    run = find_run(a.clip)
    print(build_report(run, a.out, a.lang, a.points, a.measured))


if __name__ == "__main__":
    main()
