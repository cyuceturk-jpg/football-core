"""Bench koşularının özet ölçüleri (docs/06). Kullanım: python scripts/run_summary.py runs/<koşu> [...]

ID süresi = takip ID'sinin ilk ve son görüldüğü kare arası (sn). Top oranı = en az bir "ball"
tespiti olan karelerin oranı (yanlış pozitifler dahil, doğru cevapla karşılaştırılmadı).
Koşuda `frame_quality` tablosu varsa (kare filtresi açık) kişi ve top ölçüleri sadece
geçerli karelerden hesaplanır; atılan kareler istatistiğe girmez.
"""
import glob
import json
import sys

import numpy as np
import pyarrow.parquet as pq


def load(d, k):
    files = sorted(glob.glob(f"{d}/{k}/*.parquet"))
    return pq.read_table(files).to_pydict() if files else None


for d in sys.argv[1:]:
    r = json.load(open(f"{d}/report.json"))
    n = r["frames"]
    fps = r["source"]["fps"]
    det, trk, q = load(d, "detections"), load(d, "tracks"), load(d, "frame_quality")
    ok = np.ones(n, bool)
    if q:
        for f, o in zip(q["frame"], q["ok"]):
            ok[f] = o
    seen, pc, ball = set(), np.zeros(n, int), set()
    for f, c, x, y in zip(det["frame"], det["cls"], det["x1"], det["y1"]):
        if (f, c, x, y) in seen:  # örtüşen pencerelerden gelebilecek tekrarlar
            continue
        seen.add((f, c, x, y))
        if c == "person":
            pc[f] += 1
        elif c == "ball":
            ball.add(f)
    pc_ok = pc[ok]
    # Bölgeler (docs/09): ayak noktasının kare yüksekliğindeki yeri; saha %25-85, alt kenar > %85.
    H = r["source"]["height"]
    zone_n = {"saha": 0, "alt": 0, "tribun": 0}
    saha_ids = set()
    for f, tid, fy in zip(trk["frame"], trk["track_id"], trk["foot_y"]):
        z = "tribun" if fy / H < 0.25 else "saha" if fy / H <= 0.85 else "alt"
        zone_n[z] += 1
        if z == "saha":
            saha_ids.add(tid)
    span = {}
    for f, tid in zip(trk["frame"], trk["track_id"]):
        a, b = span.get(tid, (f, f))
        span[tid] = (min(a, f), max(b, f))
    dur = np.array([(b - a + 1) / fps for a, b in span.values()])
    ff = r.get("frame_filter", {})
    print(json.dumps(dict(
        run=d.rstrip("/").split("/")[-1], size=r["config"]["detector"]["size"],
        gecerli_kare=int(ok.sum()), atilan_sn=ff.get("dropped_s", 0.0),
        kisi_ort=round(float(pc_ok.mean()), 1), kisi_med=float(np.median(pc_ok)),
        kisi_min=int(pc_ok.min()), kisi_max=int(pc_ok.max()),
        top_orani=round(100 * len([f for f in ball if ok[f]]) / int(ok.sum()), 1),
        id_sayisi=len(span), id_med_sn=round(float(np.median(dur)), 1),
        id_10sn_ustu=int((dur > 10).sum()), id_1sn_alti=int((dur < 1).sum()),
        takip_sifirlama=r.get("tracker_resets", 0),
        iz_saha_kare=round(zone_n["saha"] / n, 1), iz_alt_kare=round(zone_n["alt"] / n, 2),
        iz_tribun_kare=round(zone_n["tribun"] / n, 2), saha_id=len(saha_ids),
        saha_disi=r.get("pitch", {}).get("off_pitch"),
        fps=r["fps"], rt=r["realtime_factor"], detect_ms=round(1000 * r["stage_s"]["detect"] / n, 1),
        filtre_ms=round(1000 * r["stage_s"].get("frame_filter", 0) / n, 2),
        track_ms=round(1000 * r["stage_s"]["track"] / n, 1), rss=r["peak_rss_mb"],
    ), ensure_ascii=False))
