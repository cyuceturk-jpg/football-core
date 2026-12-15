"""Match report skeleton: a single-file HTML from one run, with no external dependencies, printable to PDF.

Contents: clip info, team comparison (possession, passes), a player (track) table, one frame of the pitch
radar, team heat maps and a "known limitations" box. All numbers are computed from the run tables; the
radar/passes are produced if missing (homography points `configs/homography/<clip>.yaml`).

The texts live in one place, the `TEXT` dictionary (TR/EN). Each file prints a single language:
`match_report.en.html` and `match_report.tr.html` (no language button and no JS); prints as one A4 page.

Usage:
    futbol-report my_clip                        # newest run -> runs/<run>/match_report.en.html + match_report.tr.html
    futbol-report runs/<run> --lang en --measured measured.json   # one language; accuracy json optional
WARNING: the data comes from broadcast footage; metre values are APPROXIMATE, a "track" is not a player.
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
from futbol.colors import add_palette_arg, get_palette, is_ring, set_palette, team_hex
from futbol.names import player_names
from futbol.overrides import apply_team_frames
from futbol.radar import L, W, excluded_track_ids, pitch_lines, project, colour_roles
from futbol.stats import heatmap, smooth_track, track_distance

SPRINT_MS = 7.0        # 25.2 km/h
SPRINT_MIN_S = 1.0
MIN_TRACK_S = 10.0     # shortest track that enters the table
TEAM_ID = {0: "A", 1: "B"}

MEASURED_KEYS = ("ball_wrong", "ball_total", "ball_found")


def load_measured(path: Path | None) -> dict[str, int] | None:
    """Reads accuracy numbers from a json file ({"ball_wrong", "ball_total", "ball_found"}); None if absent or incomplete."""
    if path is None or not Path(path).exists():
        return None
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: int(m[k]) for k in MEASURED_KEYS} if all(k in m for k in MEASURED_KEYS) and m["ball_total"] > 0 else None


@dataclass(frozen=True)
class ReportOptions:
    """Optional report behaviour. The defaults reproduce the broadcast report exactly.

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
    source_note: str | None = None
    speed_fn: Callable[[np.ndarray, np.ndarray, float], dict[str, float]] | None = None
    sprint_fn: Callable[[np.ndarray, np.ndarray, float], tuple[int, float]] | None = None
    sprint_ms: float = SPRINT_MS
    sprint_min_s: float = SPRINT_MIN_S
    ball_to_pitch: Callable[[float, float], tuple[float, float]] | None = None
    texts: dict[str, dict[str, str]] | None = None
    extra_limits: tuple[tuple[str, str], ...] = ()


# ------------------------------------------------------------------------------------------- texts
TEXT: dict[str, dict[str, str]] = {
    "tr": {
        "title": "Maç Raporu (iskelet)",
        "subtitle": "Tek kamera yayın görüntüsünden otomatik analiz",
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
        "radar_cap": "{t} sn: oyuncular (takım rengi; sarı: hakem, gri: kaleci, halka: atanmamış) ve top (turuncu, görüntü izdüşümü ≈)",
        "heat_cap": "Takım {t}: konum süresi (sn), 1 m hücre, ≈",
        "trk_title": "İz ısı haritası (iz {n})", "trk_hint": "Bir oyuncu satırına tıklayın: yalnız o izin ısı haritası.",
        "trk_close": "Kapat",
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
        "lim_pass": "Pas tespiti sahiplik değişimine dayanır; havadaki uzun paslar ve kısa dokunuşlar kaçabilir.",
        "lim_gt": "Doğruluk ölçümü elle etiketli karelerde yapıldı; başka maça genellenemez.",
        "sec_source": "Kaynak",
        "none": "—",
    },
    "en": {
        "title": "Match Report (skeleton)",
        "subtitle": "Automatic analysis from single-camera broadcast footage",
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
        "radar_cap": "{t} s: players (team colour; yellow: referee, grey: goalkeeper, ring: unassigned) and ball (orange, image projection ≈)",
        "heat_cap": "Team {t}: time spent (s), 1 m cells, ≈",
        "trk_title": "Track heat map (track {n})", "trk_hint": "Click a player row: heat map of that track only.",
        "trk_close": "Close",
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
        "lim_pass": "Pass detection is based on possession change; long aerial passes and quick touches can be missed.",
        "lim_gt": "Accuracy was measured on hand-labelled frames; it does not generalise to other matches.",
        "sec_source": "Source",
        "none": "—",
    },
}
LANGS = ("tr", "en")


def num(v: float | None, d: int = 0, lang: str = "tr") -> str:
    if v is None:
        return TEXT[lang]["none"]
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if lang == "tr" else s


def T(key: str, lang: str = "en", texts: dict[str, dict[str, str]] | None = None, **kw: Any) -> str:
    """HTML-escaped TEXT[lang][key] with numbers formatted for `lang`; `texts` replaces the table (see merged_texts)."""
    args = {k: (num(v, 1 if isinstance(v, float) else 0, lang) if isinstance(v, (int, float)) else v)
            for k, v in kw.items()}
    return html.escape((texts or TEXT)[lang][key].format(**args))


_T = T


def merged_texts(options: ReportOptions | None) -> dict[str, dict[str, str]]:
    """TEXT with the per-language overrides of `options` applied (TEXT itself is never modified)."""
    over = (options.texts if options else None) or {}
    return {lg: {**TEXT[lg], **over.get(lg, {})} for lg in LANGS}


def linkify(text: str) -> str:
    """HTML-escape plain text and turn http(s) URLs into links."""
    return re.sub(r"(https?://[^\s<]*[^\s<.,;:)])", r'<a href="\1">\1</a>', html.escape(text, quote=False))


# ------------------------------------------------------------------------------------------- data
def find_run(arg: str, runs_dir: Path = Path("runs")) -> Path:
    p = Path(arg)
    if p.is_dir() and (p / "report.json").exists():
        return p
    cands = [d for d in runs_dir.glob(f"{p.stem}-*") if (d / "report.json").exists() and (d / "team_frames").exists()]
    if not cands:
        raise SystemExit(f"run not found: {arg} (looked for runs/{p.stem}-* with a team_frames table)")
    return max(cands, key=lambda d: d.name)


def ensure_analysis(run: Path, points: Path | None) -> None:
    """Build the radar and pass tables (every time; each takes seconds)."""
    from futbol.passes import detect_passes, write_passes
    from futbol.radar import build_radar

    rep = json.loads((run / "report.json").read_text())
    stem = Path(rep["video"]).stem
    pts = points or Path("configs/homography") / f"{stem}.yaml"
    if not pts.exists():
        raise SystemExit(f"homography points file missing: {pts}")
    build_radar(run, pts)
    write_passes(run, detect_passes(run))


def team_colors(run: Path | None = None) -> dict[int, str]:
    """Marker colour per team from the chosen palette (futbol.colors); `run` is kept for older callers."""
    return dict(get_palette().fill)


def collect(run: Path, options: ReportOptions | None = None) -> dict[str, Any]:
    opt = options or ReportOptions()
    speed_fn = opt.speed_fn or track_distance
    sprint_fn = opt.sprint_fn or (lambda t, xy, fps: _sprints(t, xy, fps, opt.sprint_ms, opt.sprint_min_s))
    rep = json.loads((run / "report.json").read_text())
    fps = rep["source"]["fps"]
    radar = read_run_table(run, "radar")
    tf = apply_team_frames(run, read_run_table(run, "team_frames"))   # goalkeeper / referee lists -> "other"
    trk = read_run_table(run, "tracks")
    ball = read_run_table(run, "ball")
    excluded = excluded_track_ids(run)
    names = player_names(run)

    votes: dict[int, list[int]] = {}
    for i, t in zip(tf["track_id"], tf["team"]):
        votes.setdefault(int(i), []).append(int(t))
    team_of = {i: int(np.bincount(v).argmax()) for i, v in votes.items()}
    team_at = {(f, i): t for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"])}

    # --- ball possession (A/B), from frames with a known owner
    own = {0: 0, 1: 0}
    n_ball = len(ball["frame"]) if ball else 0
    for f, o, s in zip(ball["frame"], ball["owner"], ball["suspicious"]) if ball else []:
        if o >= 0 and not s:
            t = team_at.get((f, int(o)), team_of.get(int(o)))
            if t in own:
                own[t] += 1
    known = sum(own.values())
    n_frames = int(rep["frames"])

    # --- passes
    passes = json.loads(json.dumps(_read_passes(run)))
    by_team = {t: {"ok": 0, "short": 0, "long": 0, "lost": 0} for t in (0, 1)}
    given: dict[int, list[int]] = {}
    for e in passes:
        t = {"A": 0, "B": 1}.get(e["from_team"])
        if t is None:
            continue
        if e["result"] == "completed_pass":
            by_team[t]["ok"] += 1
            by_team[t]["short" if e["length"] != "long" else "long"] += 1
            given.setdefault(int(e["from_track"]), [0, 0, 0])[0] += 1
            given.setdefault(int(e["to_track"]), [0, 0, 0])[1] += 1
        elif e["result"] == "turnover":
            by_team[t]["lost"] += 1
            given.setdefault(int(e["from_track"]), [0, 0, 0])[2] += 1

    # --- distance, speed, sprints per track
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
        rows.append({"track": int(i), "name": names.get(int(i), f"track {int(i)}"), "team": team,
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
    """Stretches with smoothed speed above sprint_ms lasting at least sprint_min_s: (count, distance in m)."""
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


# ----------------------------------------------------------------------------------------- images
def _pitch_svg_lines() -> str:
    out = []
    for ln in pitch_lines():
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in ln)
        out.append(f'<polyline points="{pts}" />')
    return "".join(out)


def radar_svg(d: dict[str, Any], run: Path,
              ball_to_pitch: Callable[[float, float], tuple[float, float]] | None = None) -> tuple[str, float]:
    """Bird's-eye SVG for the frame near the middle where the most players are visible."""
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
    pal = get_palette()
    roles = colour_roles(run)        # keeper grey / referee yellow
    for k in by_f[f0]:
        i = int(radar["track_id"][k])
        px, py = radar["px"][k], radar["py"][k]
        if not (-3 <= px <= L + 3 and -3 <= py <= W + 3):
            continue
        t = at.get((f0, i), d["team_of"].get(i, 2))
        col = team_hex(t, roles.get(i, ""))
        if is_ring(t, roles.get(i, "")):          # neutral "other" track: ring only
            dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.25" fill="none" stroke="#1f2933" stroke-width=".9"/>'
                        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.25" fill="none" stroke="{col}" stroke-width=".5"/>')
        else:
            dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.25" fill="{col}" stroke="#1f2933" stroke-width=".35"/>')
    # ball: project the image point onto the pitch with the homography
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
           f'<rect x="-3" y="-3" width="{L + 6}" height="{W + 6}" rx="1.5" fill="{pal.pitch_bg}"/>'
           f'<g fill="none" stroke="{pal.pitch_line}" stroke-width=".35">{_pitch_svg_lines()}</g>{"".join(dots)}</svg>')
    return svg, f0 / fps


def heat_png(h: np.ndarray, color: str, px_per_m: int = 5) -> str:
    """Heat map for a light theme: white -> team colour; grey pitch lines. Base64 PNG."""
    import cv2

    hh = cv2.resize(h / max(h.max(), 1e-9), (int(L * px_per_m), int(W * px_per_m)), interpolation=cv2.INTER_CUBIC)
    a = np.clip(hh, 0, 1) ** 0.6
    pal = get_palette()
    base = np.array(pal.heat_base, float)
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    img = base[None, None, :] * (1 - a[..., None]) + np.array(rgb, float)[None, None, :] * a[..., None]
    img = img.astype(np.uint8)
    for ln in pitch_lines():
        cv2.polylines(img, [(ln * px_per_m).astype(np.int32)], False, pal.heat_line, 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


TRACK_HZ = 5          # positions embedded per second (sub-sampled radar rows)
TRACK_JS = """
(function(){var D=JSON.parse(document.getElementById('tkdata').textContent),P=document.getElementById('tk'),
C=P.querySelector('canvas'),X=C.getContext('2d'),PX=5,N=D.q;C.width=Math.round(D.L*PX);C.height=Math.round(D.W*PX);
function rgb(h){return[1,3,5].map(function(i){return parseInt(h.substr(i,2),16)})}
function show(id){var t=D.tracks[id];if(!t)return;var gw=Math.ceil(D.L),gh=Math.ceil(D.W),g=new Float32Array(gw*gh),R=4,S=1.5,i,j,k;
for(k=0;k<t.length;k+=2){var x=t[k]/N,y=t[k+1]/N,cx=Math.floor(x),cy=Math.floor(y);
for(i=-R;i<=R;i++)for(j=-R;j<=R;j++){var gx=cx+i,gy=cy+j;if(gx<0||gy<0||gx>=gw||gy>=gh)continue;
var dx=gx+.5-x,dy=gy+.5-y;g[gy*gw+gx]+=Math.exp(-(dx*dx+dy*dy)/(2*S*S))/D.hz}}
var m=0;for(i=0;i<g.length;i++)if(g[i]>m)m=g[i];var b=rgb(D.base),c=rgb(D.colors[id]),im=X.createImageData(C.width,C.height);
for(var py=0;py<C.height;py++)for(var px=0;px<C.width;px++){var v=Math.pow(g[Math.floor(py/PX)*gw+Math.floor(px/PX)]/(m||1),.6),o=(py*C.width+px)*4;
for(k=0;k<3;k++)im.data[o+k]=b[k]*(1-v)+c[k]*v;im.data[o+3]=255}
X.putImageData(im,0,0);X.strokeStyle=D.line;X.lineWidth=1;
D.lines.forEach(function(l){X.beginPath();for(k=0;k<l.length;k+=2){var u=l[k]*PX,w=l[k+1]*PX;k?X.lineTo(u,w):X.moveTo(u,w)}X.stroke()});
P.querySelector('h3').textContent=D.title.replace('{n}',id);P.hidden=false}
document.querySelectorAll('tr.trk').forEach(function(r){var f=function(){show(r.getAttribute('data-track'))};
r.addEventListener('click',f);r.addEventListener('keydown',function(e){if(e.key==='Enter')f()})});
P.querySelector('button').addEventListener('click',function(){P.hidden=true})})();
"""


def _track_heat_panel(d: dict[str, Any], rows: list[dict[str, Any]], T: Callable[..., str], pal: Any) -> str:
    """Click-a-row panel: heat map of one track, drawn by a few lines of inline JS from embedded positions.

    Single file, no external resources. Positions come from the radar table, sub-sampled to TRACK_HZ per second and
    rounded to 0.1 m (stored as integer decimetres)."""
    radar = d["radar"]
    want = {int(r["track"]): r["team"] for r in rows}
    step = max(1, round(d["fps"] / TRACK_HZ))
    tracks: dict[int, list[int]] = {i: [] for i in want}
    for f, i, px, py in zip(radar["frame"], radar["track_id"], radar["px"], radar["py"]):
        i = int(i)
        if i in tracks and int(f) % step == 0 and 0 <= px <= L and 0 <= py <= W:
            tracks[i] += [int(round(px * 10)), int(round(py * 10))]
    data = {"q": 10, "hz": TRACK_HZ, "L": L, "W": W, "base": "#%02x%02x%02x" % tuple(pal.heat_base),
            "line": "#%02x%02x%02x" % tuple(pal.heat_line), "title": T("trk_title", n="{n}"),
            "colors": {str(i): pal.fill[t] for i, t in want.items()},
            "lines": [[round(float(v), 1) for xy in ln for v in xy] for ln in pitch_lines()],
            "tracks": {str(i): v for i, v in tracks.items() if v}}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (f'<aside id="tk" hidden aria-live="polite"><button type="button">{T("trk_close")}</button><h3></h3><canvas></canvas></aside>'
            f'<script type="application/json" id="tkdata">{blob}</script><script>{TRACK_JS}</script>')


# ------------------------------------------------------------------------------------------- HTML
CSS = (".exp{display:inline-block;font-size:9px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;"
           "border:1px solid #f0c36d;background:#fff7e6;color:#8a5a00;border-radius:99px;padding:0 6px;margin-left:4px;vertical-align:middle}")

CSS = """
:root{--ink:#1f2933;--mute:#616e7c;--line:#e4e7eb;--bg:#f7f8fa;--card:#fff;--a:__A__;--b:__B__;--warn:#fff7e6;--warnl:#f0c36d}
*{box-sizing:border-box}html{-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.page{max-width:1120px;margin:18px auto;padding:20px 24px;background:#fff;border:1px solid var(--line);border-radius:10px}
header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;border-bottom:2px solid var(--ink);padding-bottom:10px;margin-bottom:12px}
h1{font-size:22px;margin:0 0 2px;letter-spacing:-.01em}.sub{color:var(--mute);margin:0}
.meta{display:grid;grid-template-columns:repeat(5,auto);gap:4px 18px;font-size:12px;color:var(--mute);margin-top:6px}
.meta b{display:block;color:var(--ink);font-size:13px;font-weight:600}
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
tr.trk{cursor:pointer}tr.trk:hover td,tr.trk:focus td{background:#eef3f8;outline:none}
#tk{position:fixed;right:16px;bottom:16px;width:380px;background:var(--card);border:1px solid var(--line);border-radius:8px;
box-shadow:0 6px 24px rgba(31,41,51,.22);padding:10px 12px 8px;z-index:5}
#tk h3{margin:0 0 6px;font-size:12px}#tk button{float:right;border:1px solid var(--line);background:#fff;border-radius:4px;cursor:pointer;font-size:11px}
#tk canvas{width:100%;display:block;border-radius:4px}
@page{size:A4 portrait;margin:6mm}
@media print{#tk,.nohint{display:none!important}body{background:#fff}.page{margin:0;border:0;padding:0;width:1060px;max-width:none;zoom:.67}
td,th{padding:1.5px 5px}.limits ul{columns:2}}
"""


def render(d: dict[str, Any], run: Path, lang: str, clip: str, measured: dict[str, int] | None = None,
           options: ReportOptions | None = None) -> str:
    opt = options or ReportOptions()
    texts = merged_texts(opt)

    def T(key: str, **kw: Any) -> str:           # text lookup for this report's language, honours opt.texts
        return _T(key, lang, texts, **kw)

    def lab(key: str) -> str:
        return T(key)

    rep, rows = d["rep"], d["rows"]
    src = rep["source"]
    wts = rep.get("config", {}).get("detector", {}).get("weights")
    model = f"RF-DETR Small ({Path(wts).parent.name})" if wts else "RF-DETR Small (COCO)"
    own, known = d["own"], d["known"]
    pa = 100 * own[0] / known if known else 0.0
    cov = 100 * known / max(d["n_ball"], 1) if d["n_ball"] else 0.0
    cov_frames = 100 * known / max(d["n_frames"], 1)
    team_name = {t: html.escape(texts[lang]["team_n"].format(n=TEAM_ID[t])) for t in (0, 1)}
    # shirt colour name (same source as names.py): "White Player1" -> "White"
    pal = get_palette()
    css = CSS.replace("__A__", pal.accent[0]).replace("__B__", pal.accent[1])
    pn = {t: next((r["name"].split(" Player")[0] for r in rows if r["team"] == t), "") for t in (0, 1)}

    def pct_text(v: float) -> str:               # Turkish writes the sign first: %63; English: 63%
        return f"%{v:.0f}" if lang == "tr" else f"{v:.0f}%"

    def tcard(t: int) -> str:
        b = d["by_team"][t]
        tr = [r for r in rows if r["team"] == t]
        dist = sum(r["dist"] for r in tr)
        spr = sum(r["sprints"] for r in tr)
        pp = 100 * own[t] / known if known else 0
        kp = [("possession", pct_text(pp)), ("passes", str(b["ok"])), ("short", str(b["short"])),
              ("long", str(b["long"])), ("lost", str(b["lost"])),
              ("distance", f"{num(dist / 1000, 1, lang)} km"), ("sprints", str(spr))]
        lines = "".join(f'<div class="kpi"><span>{lab(k)}</span><span>{v}</span></div>' for k, v in kp)
        return (f'<div class="tcard" style="border-top:3px solid {pal.accent[t]}"><h3><span class="sw" style="background:{d["colors"][t]}"></span>'
                f'{team_name[t]} <span class="cap" style="margin:0">{html.escape(pn[t])}</span></h3>{lines}</div>')

    def pct(v: float) -> str:
        return pct_text(v)

    bar = (f'<div class="bar" role="img" aria-label="possession"><div style="width:{pa:.1f}%;background:{pal.accent[0]}">{pct(pa) if pa >= 8 else ""}</div>'
           f'<div style="width:{100 - pa:.1f}%;background:{pal.accent[1]}">{pct(100 - pa) if 100 - pa >= 8 else ""}</div></div>')

    body_rows, cur = [], None
    for r in rows:
        if r["team"] != cur:
            cur = r["team"]
            body_rows.append(f'<tr class="team"><td colspan="9"><span class="sw" style="background:{d["colors"][cur]}"></span> {team_name[cur]}</td></tr>')
        cells = [html.escape(r["name"]), num(r["dist"], 0, lang), num(r["dur"], 0, lang),
                 num(r["avg"], 1, lang), num(r["vmax"], 1, lang),
                 str(r["sprints"]), str(r["given"]), str(r["recv"]), str(r["lost"])]
        body_rows.append(f'<tr class="trk" data-track="{r["track"]}" tabindex="0">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    heads = ["col_player", "col_dist", "col_time", "col_avg", "col_max", "col_sprint", "col_pass", "col_recv", "col_lost"]
    table = ('<table><thead><tr>' + "".join(f"<th>{lab(h)}</th>" for h in heads) + "</tr></thead><tbody>"
             + "".join(body_rows) + "</tbody></table>")

    track_panel = _track_heat_panel(d, rows, T, pal)
    radar, t_radar = radar_svg(d, run, opt.ball_to_pitch)
    heats = "".join(
        f'<figure style="margin:0"><img class="heat" alt="heat" src="{heat_png(d["heat"][t], pal.fill[t])}"/>'
        f'<figcaption class="cap">{T("heat_cap", t=TEAM_ID[t])}</figcaption></figure>' for t in (0, 1))

    m = measured
    ball_limit = (T("lim_ball", wrong=round(100 * m["ball_wrong"] / m["ball_total"]), w=m["ball_wrong"], n=m["ball_total"], f=m["ball_found"])
                  if m else T("lim_ball_none"))
    limits = [ball_limit,
              (T("lim_h", med=d["drift_med"], mx=d["drift_max"]) if d["drift_med"] is not None else ""),
              T("lim_track"), T("lim_team"), T("lim_pass"), (T("lim_gt") if m else ""),
              *[html.escape(e[0 if lang == "tr" else 1]) for e in opt.extra_limits]]
    dur = rep.get("video_s", d["n_frames"] / d["fps"])
    meta = [("clip", clip), ("duration", f"{dur:.0f} s"), ("resolution", f'{src["width"]}×{src["height"]} @ {src["fps"]:.0f}'),
            ("model", model), ("generated", __import__("time").strftime("%Y-%m-%d"))]
    meta_html = "".join(f"<div>{T(k)}<b>{html.escape(v)}</b></div>" for k, v in meta)
    source_box = (f'<section class="source"><h2>{T("sec_source")}</h2><p style="margin:0">{linkify(opt.source_note)}</p></section>'
                  if opt.source_note else "")
    return f"""<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(clip)} · {html.escape(texts[lang]["title"])}</title><style>{css}</style></head><body><div class="page">
<header><div><h1>{T("title")}</h1><p class="sub">{T("subtitle")}</p>
<div class="meta">{meta_html}</div></div></header>
<div class="grid">
<section><h2>{T("sec_teams")}</h2>{bar}<div class="teams">{tcard(0)}{tcard(1)}</div>
<p class="cap">{T("poss_cov", cov=round(cov_frames), n=known)}</p></section>
<section><h2>{T("sec_radar")}</h2>{radar}<p class="cap">{T("radar_cap", t=round(t_radar, 1))}</p></section>
<section><h2>{T("sec_players")}</h2>{table}<p class="cap nohint">{T("trk_hint")}</p><p class="cap">{T("table_note", shown=len(rows), min=int(MIN_TRACK_S), other=d["other"])} {T("sprint_def", v=round(opt.sprint_ms * 3.6, 1), s=opt.sprint_min_s)}</p></section>
<section><h2>{T("sec_heat")}</h2><div class="heats">{heats}</div></section>
</div>
{track_panel}{source_box}<section class="limits"><h2>{T("sec_limits")}</h2><ul>{"".join(f"<li>{x}</li>" for x in limits if x)}</ul></section>
<footer>futbol-report · {html.escape(run.name)}</footer></div></body></html>"""


def build_report(run: Path, out: Path | None = None, lang: str | None = None, points: Path | None = None,
                 measured: Path | None = None, options: ReportOptions | None = None) -> list[Path]:
    """Writes `match_report.<lang>.html` for each language (both when `lang` is None); returns the paths.
    `out` (a file name) is only valid together with `lang`."""
    if out is not None and lang is None:
        raise ValueError("out needs lang: one file name cannot hold two languages")
    ensure_analysis(run, points)
    d = collect(run, options)
    clip = Path(d["rep"]["video"]).stem
    m = load_measured(measured)
    paths = []
    for lg in ([lang] if lang else LANGS):
        path = out or run / f"match_report.{lg}.html"
        path.write_text(render(d, run, lg, clip, m, options), encoding="utf-8")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="One-page HTML match report: match_report.en.html + match_report.tr.html")
    p.add_argument("clip", help="clip name (e.g. my_clip) or run folder")
    p.add_argument("--lang", choices=LANGS, help="write only this language (default: both)")
    p.add_argument("--out", type=Path, help="output file; only with --lang")
    p.add_argument("--points", type=Path, help="homography points (default configs/homography/<clip>.yaml)")
    add_palette_arg(p)
    p.add_argument("--measured", type=Path, help='json with {"ball_wrong", "ball_total", "ball_found"}; omitted: "not measured"')
    a = p.parse_args(argv)
    set_palette(a.palette)
    if a.out and not a.lang:
        p.error("--out needs --lang")
    run = find_run(a.clip)
    for path in build_report(run, a.out, a.lang, a.points, a.measured):
        print(path)


if __name__ == "__main__":
    main()
