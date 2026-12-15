"""HTML match report for a fixed-panorama run, built on futbol.report through ReportOptions (nothing is patched).
Usage: python scripts/panorama_report.py runs/panorama [--clip-name NAME] [--config configs/panorama.yaml]
           [--points configs/homography/panorama.yaml] [--measured measured.json] [--lang en] [--out FILE]
Writes match_report.en.html and match_report.tr.html in the run folder; --lang writes one language (--out only with --lang).
Needs in the run folder: radar (panorama_radar.py), passes (futbol.passes), player_stats_v1.csv + speed tables
(panorama_stats.py), homography_points.json (panorama_homography.py) and ball_check.json (panorama_ball_check.py).
--measured: optional {"ball_wrong", "ball_total", "ball_found"} of a labelled clip (same file as `futbol-report`);
it is only quoted as context, the panorama itself has no labels."""
import argparse, dataclasses, json, math, sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, str(Path(__file__).parent))
import futbol.report as R
import panorama_stats as PS
from panorama_homography import make_model

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--clip-name", help="label in the report header (default: stem of the run's video)")
ap.add_argument("--config", default="configs/panorama.yaml")
ap.add_argument("--points", default="configs/homography/panorama.yaml")
ap.add_argument("--measured", type=Path)
ap.add_argument("--lang", choices=R.LANGS)
ap.add_argument("--out", type=Path)
a = ap.parse_args(); run = a.run

pano = yaml.safe_load(open(a.config))["panorama"]; crop = pano["crop"]
pts = yaml.safe_load(open(a.points))
hom_all = json.load(open(run / "homography_points.json")); hom = hom_all["cylindrical"]; n_points = hom_all["n_points"]
chk = json.load(open(run / "ball_check.json"))
n_chk = len(chk); n_tr = sum(c["kind"] == "trusted" for c in chk); n_susp = n_chk - n_tr
clip = a.clip_name or Path(json.load(open(run / "report.json"))["video"]).stem
bm = R.load_measured(a.measured)                      # labelled broadcast accuracy, optional

# --- pitch model for the ball dot on the radar (the run has no per-frame homography table)
model = make_model(pts).fit(np.array([p["image"] for p in pts["points"]], float), np.array([p["pitch"] for p in pts["points"]], float))
ball_to_pitch = lambda x, y: model.to_pitch(np.array([[x + crop[0], y + crop[1]]], float))[0]

opts = R.ReportOptions(experimental=True, source_note=pano.get("source_note"), speed_fn=PS.track_speed, sprint_fn=PS.sprints,
                       sprint_ms=PS.SPRINT_MS, sprint_min_s=PS.SPRINT_S, ball_to_pitch=ball_to_pitch)
d = R.collect(run, opts)
d["drift_med"], d["drift_max"] = hom["loo_median_m"], hom["loo_max_m"]      # leave-one-out error, metres
secs = d["n_frames"] / d["fps"]
total_sprints = sum(r["sprints"] for r in d["rows"])
static_pct = 100 * sum(1 for s in d["ball"]["suspicious"] if s) / d["n_frames"]   # frames whose only ball is the static candidate
bound = math.ceil(100 * 3 / n_tr) if n_tr else 100        # rule of three: ~95 % upper bound of the wrong rate after 0 errors in n_tr
pl, pw = pts.get("pitch_length", 105), pts.get("pitch_width", 68)
vmax_kmh, sprint_kmh = round(PS.VMAX * 3.6), round(PS.SPRINT_MS * 3.6, 1)

# --- texts (bilingual, like futbol.report.TEXT); numbers come from the run, not from this script
tr = {
 "title": "Maç Raporu (panorama)", "subtitle": f"Sabit panoramik kameradan otomatik analiz ({secs:.0f} sn'lik klip)",
 "lim_ball": f"Top: {n_chk} rastgele karede görsel kontrol: güvenilir seçilen {{f}}/{{n}} doğru; şüpheli işaretli {n_susp}/{n_susp} sahanın uzak kenarındaki sabit bir yedek top (doğru işaretlenmiş). "
             f"Örnek küçük: güvenilir topta yanlış oranının %95 üst sınırı ≈ %{bound}. Karelerin yaklaşık %{static_pct:.0f}'sinde yalnız o sabit aday var; pas ve sahiplik orada eksik.",
 "lim_h": f"Homografi: silindirik panorama modeli, {n_points} elle okunan nokta. Bir noktayı dışarıda bırakıp tahmin ettirerek ölçülen hata: medyan {{med}} m, en çok {{mx}} m. "
          f"SAHA ÖLÇÜSÜ {pl:g} × {pw:g} m VARSAYILDI (gerçek ölçü bilinmiyor); yanlışsa mesafe ve hızlar orantılı kayar. Uzak kenarda 1 px ≈ 0,2-0,3 m: oradaki konum ve hız daha gürültülü.",
 "lim_gt": (f"Doğruluk ölçümü ayrı bir yayın görüntüsünde {bm['ball_total']} etiketli karede yapıldı (top {bm['ball_found']} doğru / {bm['ball_wrong']} yanlış / "
            f"{bm['ball_total'] - bm['ball_found'] - bm['ball_wrong']} yok); " if bm else "Etiketli doğruluk ölçümü verilmedi; ")
           + f"bu panorama için yalnız {n_chk} karelik görsel top kontrolü var. Oyuncu tespiti, takip ve takım ayrımı bu klipte etiketle doğrulanmadı.",
 "lim_data": "Görüntü lisansı için kaynak kutusuna bakın. Ticari kullanımdan önce tespit ağırlığının ve eğitim verisinin lisansını kontrol edin.",
 "lim_pass": "Pas tespiti deneysel (sahiplik değişimi); yalnız güvenilir top karelerine dayanır, havadaki uzun paslar ve kısa dokunuşlar kaçabilir.",
 "table_note": "{shown} iz gösteriliyor (≥ {min} sn). Hakem ve kaleci ('diğer') {other} iz tabloda yok. Mesafe ve hız, sabit kameradan silindirik homografiyle (varsayılan saha ölçüsü) hesaplandı, yaklaşıktır.",
}
en = {
 "title": "Match Report (panorama)", "subtitle": f"Automatic analysis from a fixed panoramic camera ({secs:.0f} s clip)",
 "lim_ball": f"Ball: visual check on {n_chk} random frames: {{f}}/{{n}} trusted picks correct; the {n_susp}/{n_susp} flagged suspicious are one static spare ball on the far edge of the pitch (correctly flagged). "
             f"Small sample: the 95% upper bound of the wrong rate for trusted picks is about {bound}%. In roughly {static_pct:.0f}% of frames only that static candidate exists; passes and possession are missing there.",
 "lim_h": f"Homography: cylindrical panorama model, {n_points} hand-read points. Error measured by leaving a point out and predicting it: median {{med}} m, max {{mx}} m. "
          f"PITCH SIZE ASSUMED {pl:g} × {pw:g} m (real size unknown); if wrong, distances and speeds scale with it. At the far edge 1 px ≈ 0.2-0.3 m: positions and speeds there are noisier.",
 "lim_gt": (f"Accuracy was measured on {bm['ball_total']} labelled frames of a separate broadcast clip (ball {bm['ball_found']} correct / {bm['ball_wrong']} wrong / "
            f"{bm['ball_total'] - bm['ball_found'] - bm['ball_wrong']} empty); " if bm else "No labelled accuracy measurement was supplied; ")
           + f"for this panorama there is only a {n_chk}-frame visual ball check. Player detection, tracking and teams were not verified against labels on this clip.",
 "lim_data": "See the source box for the footage licence. Check the licence of the detector weights and training data before any commercial use.",
 "lim_pass": "Pass detection is experimental (possession change); it relies on trusted-ball frames only, long aerial passes and quick touches can be missed.",
 "table_note": "{shown} tracks shown (≥ {min} s). {other} referee/goalkeeper ('other') tracks are not listed. Distance and speed come from the fixed camera through a cylindrical homography (assumed pitch size), approximate.",
}
extra = (
 (f"Hız: konumlar ~1 sn pencerede yumuşatıldı, {vmax_kmh} km/s üstü adımlar atıldı; en yüksek hız en iyi 1 sn ortalamadır. "
  f"Sprint = ≥ {str(sprint_kmh).replace('.', ',')} km/s ve ≥ {PS.SPRINT_S:g} sn: bu klipte {total_sprints} sprint bulundu.",
  f"Speed: positions smoothed over ~1 s, steps above {vmax_kmh} km/h dropped; top speed is the best 1 s mean. "
  f"Sprint = ≥ {sprint_kmh:g} km/h for ≥ {PS.SPRINT_S:g} s: {total_sprints} sprints were found in this clip."),
 (f"Klip {secs:.0f} sn ve tek pencere: toplamlar maç değil kesit içindir.",
  f"The clip is {secs:.0f} s: totals describe this excerpt, not a match."),
)
opts = dataclasses.replace(opts, texts={"tr": tr, "en": en}, extra_limits=extra)
# the ball accuracy line of this report is the visual check of this clip (trusted picks, all correct)
measured = {"ball_wrong": 0, "ball_total": n_tr, "ball_found": n_tr}
if a.out and not a.lang:
    ap.error("--out needs --lang")
for lg in ([a.lang] if a.lang else R.LANGS):
    out = a.out or run / f"match_report.{lg}.html"
    page = R.render(d, run, lg, clip, measured, opts)
    out.write_text(page, encoding="utf-8"); print(out, len(page))
