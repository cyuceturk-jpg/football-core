"""Top: aday takibi, sabit (şüpheli) adaylar, karede tek top seçimi, sahip ve sahiplik doldurma.

Pencere aşamasıdır (WindowStage): hem "aday sonradan hareket etti mi" hem de
"top boşluktan sonra nerede çıktı" sorusu için geleceği görmek gerekir.

1) Aday takibi ve sabit aday kuralı (11.12.2026)
   COCO modeli penaltı noktasını top sanabiliyor. Her top tespiti, kamera hareketi
   telafi edilerek (camera.py) kareden kareye bir "aday"a bağlanır.
   - Aday, ilk konumundan (sahaya göre) `static_px + drift_px_per_frame x geçen kare`
     kadar uzaklaşmışsa "hareketli"dir. Eşiğin zamanla büyümesi, kare kare kamera
     tahmininin birikimli hatasını karşılar (ölçüm: docs/09). Aday `stale_s`'ten uzun
     görünmezse referans yenilenir. Bu bayrak kalıcıdır: oraya hareket ederek gelmiş ve şimdi duran
     top (serbest vuruş, faul, korner, taç) asla şüpheli olmaz.
   - En az `min_obs` kez görülmüş ve görüldüğü süre boyunca hiç hareket etmemiş aday
     SİLİNMEZ, `suspicious=True` işaretlenir. Daha az görülen aday hakkında karar
     verilemez (havadaki topun tek karelik tespiti olabilir); şüpheli sayılmaz. Karar geriye dönüktür: aday sonradan hareket ederse ilk kareleri de
     şüpheli sayılmaz.
   - Aynı karede hareketli bir aday varsa o seçilir.
   - Şüpheli tespitlerin sahibi yoktur ve sahiplik doldurmasında çapa olmaz.
   Eşleştirme: en az 3 kare görülmüş ve hiç kımıldamamış aday yalnız dar yarıçapta
   (static_px x 1,5) eşleşir; böylece üstünden geçen gerçek top penaltı noktasını
   "hareketli" yapamaz. Yeni ve hareketli adaylar geniş yarıçapta (gate_px).

2) Sahiplik boşluğu doldurma (10.12.2026)
   Top bir oyuncunun yanında kaybolur ve `max_gap_s` içinde yine aynı oyuncunun
   yanında çıkarsa, aradaki kareler `source="possession"` ile doldurulur. Konum:
   oyuncunun ayak noktası (o karede takip yoksa doğrusal ara değer).
   "Yanında": top-ayak mesafesi <= near_ratio x oyuncu kutu boyu.

3) Histerezis (11.12.2026; ölçüm: docs/13)
   Fine-tune modelde vuruş anındaki / ayağın altındaki top düşük güvenle (0,08-0,25) bulunuyor
   ve 0,25 eşiğinde kayboluyor. Dedektör eşiği `weak_threshold`a indirilir; eşikten düşük
   satırlar `weak=True` yazılır ve yalnız burada kullanılır: normal seçimde ve aday takibinde
   görünmezler. Boş (ya da yalnız şüpheli adayı olan) karede zayıf aday, ZİNCİRLEME bir güvenilir
   topa yakınsa kabul edilir ve `source="hysteresis"` yazılır: önceki güvenilir toptan ileri,
   sonraki güvenilir toptan geri, en çok `hyst_max_run` kare ve `hyst_s` saniye. Yarıçap kare
   aralığıyla büyür (`hyst_px` + `hyst_speed_px` x aralık). Sahiplik doldurması hysteresis
   karelerini ezmez.

4) Oyuncuya yakın sabit aday (11.12.2026; `unflag_near`): vuruş öncesi yerde duran top
   sabit aday sayılıp gizleniyordu. Ayak-top mesafesi <= unflag_near x oyuncu boyu ise aday şüpheli
   değildir. Ölçüm: docs/13.

Pencere sınırı: pencere kendi başlangıcından önceki kayıtları görmez. Aday durumu ve
son top tespiti (`ball_anchor`) sahiplik aralığının sonunda `ctx.state` ile sonraki
pencereye taşınır. max_gap_s pencere örtüşmesinden küçük olmalı. Ölçüm: docs/09.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from futbol.camera import IDENTITY, apply


class BallPossessionStage:
    name = "ball"

    def __init__(self, max_gap_s: float = 2.5, near_ratio: float = 1.0,
                 window_overlap_s: float | None = None, static_px: float = 12.0,
                 drift_px_per_frame: float = 0.3, stale_s: float = 1.0, min_obs: int = 3,
                 gate_px: float = 60.0, keep_static_s: float = 3.0, keep_moving_s: float = 0.5,
                 frame_height: int = 1080, fps: float = 25.0, flag_static: bool = True,
                 hysteresis: bool = False, hyst_s: float = 0.5, hyst_px: float = 30.0,
                 hyst_speed_px: float = 25.0, hyst_max_run: int = 10,
                 hyst_backward: bool = True, unflag_near: float | None = None) -> None:
        if window_overlap_s is not None and max_gap_s >= window_overlap_s:
            raise ValueError("ball.max_gap_s pencere örtüşmesinden (uzunluk - adım) küçük olmalı")
        self.max_gap_s = max_gap_s
        self.near_ratio = near_ratio
        self.flag_static = flag_static  # False: kural kapalı, her aday hareketli sayılır
        self.hysteresis = hysteresis
        self.unflag_near = unflag_near  # None: kural kapalı
        self.hyst_s, self.hyst_max_run, self.hyst_backward = hyst_s, hyst_max_run, hyst_backward
        k = frame_height / 1080.0       # piksel eşikleri 1080p için verilir
        self.hyst_px, self.hyst_speed = hyst_px * k, hyst_speed_px * k
        self.static_px = static_px * k
        self.gate_px = gate_px * k
        self.keep_static = max(1, int(round(keep_static_s * fps)))
        self.drift = drift_px_per_frame * k
        self.stale = max(1, int(round(stale_s * fps)))
        self.min_obs = min_obs
        self.keep_moving = max(1, int(round(keep_moving_s * fps)))
        self.params = {"max_gap_s": max_gap_s, "near_ratio": near_ratio, "static_px": static_px,
                       "drift_px_per_frame": drift_px_per_frame, "stale_s": stale_s, "min_obs": min_obs,
                       "gate_px": gate_px, "keep_static_s": keep_static_s,
                       "keep_moving_s": keep_moving_s, "flag_static": flag_static,
                       "hysteresis": hysteresis, "hyst_s": hyst_s, "hyst_px": hyst_px,
                       "hyst_speed_px": hyst_speed_px, "hyst_max_run": hyst_max_run,
                       "hyst_backward": hyst_backward, "unflag_near": unflag_near}
        self.filled = self.detected = self.gaps_filled = 0
        self.suspicious = 0             # seçilen top şüpheli (yalnız sabit aday vardı)
        self.preferred_moving = 0       # sabit aday da vardı ama hareketli seçildi
        self.hysteresis_frames = 0      # zayıf adayla doldurulan kare
        self._next_cand = 0

    # -- yardımcılar ---------------------------------------------------------
    def _owner(self, x: float, y: float, players: list[dict]) -> int:
        best, best_d = -1, math.inf
        for p in players:
            d = math.hypot(p["foot_x"] - x, p["foot_y"] - y)
            if d < best_d and d <= self.near_ratio * (p["y2"] - p["y1"]):
                best, best_d = p["track_id"], d
        return best

    def _near_player(self, r: dict, players: list[dict]) -> bool:
        """Sabit aday oyuncunun ayağındaysa (ayak-top mesafesi <= unflag_near x kutu boyu) şüpheli sayılmaz:
        topun vuruştan önce yerde durması (kaleci vuruşu, taç, serbest vuruş) penaltı noktasından ayrılır."""
        if self.unflag_near is None:
            return False
        x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
        return any(math.hypot(p["foot_x"] - x, p["foot_y"] - y) <= self.unflag_near * (p["y2"] - p["y1"])
                   for p in players)

    def _track_candidates(self, frames, balls, cams, bad, start_state, commit_end):
        """Her top tespitine aday kimliği verir. (tespit->aday, aday->hareketli mi, taşınacak durum)."""
        active = copy.deepcopy(start_state or [])
        assign: dict[tuple[int, int], int] = {}
        moved: dict[int, bool] = {c["id"]: c["moved"] for c in active}
        seen: dict[int, int] = {c["id"]: c["n"] for c in active}
        carry = None
        for f, t in frames:
            if t >= commit_end and carry is None:
                carry = copy.deepcopy(active)
            if f in bad:
                active = []             # atılan kare: adaylar sıfırlanır, tespitleri kullanılmaz
                continue
            if cams.get(f, {}).get("reset"):
                active = []             # kamera kesmesi / ilk kare: eski adaylar geçersiz
            m = cams.get(f, {}).get("m", IDENTITY)
            for c in active:
                c["x"], c["y"] = apply(m, c["x"], c["y"])
                c["ox"], c["oy"] = apply(m, c["ox"], c["oy"])
            dets = balls.get(f, [])
            pairs = []
            for j, r in enumerate(dets):
                x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
                for i, c in enumerate(active):
                    d = math.hypot(c["x"] - x, c["y"] - y)
                    # Yerleşik sabit aday (>= 3 kare görülmüş, hiç kımıldamamış) dar yarıçapta
                    # eşleşir: üstünden geçen gerçek top onu "hareketli" yapamaz. Yeni aday ve
                    # hareketli aday geniş yarıçapta (hızlı top kareler arası 20+ px atlar).
                    settled = not c["moved"] and c["n"] >= 3
                    tight = 1.5 * self.static_px + self.drift * (f - c["last"])
                    if d <= (tight if settled else self.gate_px):
                        pairs.append((d, i, j, x, y))
            used_c, used_d = set(), set()
            for d, i, j, x, y in sorted(pairs):
                if i in used_c or j in used_d:
                    continue
                used_c.add(i), used_d.add(j)
                c = active[i]
                c["x"], c["y"], c["last"] = x, y, f
                c["n"] += 1
                if f - c["last_seen"] > self.stale:
                    # Aday uzun süre görünmedi: kamera telafisinin birikimli hatası gerçek
                    # hareketten ayırt edilemez. Karar verme, referansı yenile.
                    c["ox"], c["oy"], c["of"] = x, y, f
                elif math.hypot(x - c["ox"], y - c["oy"]) > self.static_px + self.drift * (f - c["of"]):
                    # Eşik zamanla büyür: kamera telafisi kare başına ~drift px kayabilir.
                    # Yavaş sürülen gerçek top (>= ~1 px/kare) birkaç düzine karede eşiği geçer.
                    c["moved"] = True
                c["last_seen"] = f
                moved[c["id"]] = moved.get(c["id"], False) or c["moved"]
                seen[c["id"]] = seen.get(c["id"], 0) + 1
                assign[(f, j)] = c["id"]
            for j, r in enumerate(dets):
                if j in used_d:
                    continue
                x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
                c = {"id": self._next_cand, "x": x, "y": y, "ox": x, "oy": y, "of": f, "last": f,
                     "last_seen": f, "moved": False, "n": 1}
                self._next_cand += 1
                active.append(c)
                moved[c["id"]] = False
                seen[c["id"]] = 1
                assign[(f, j)] = c["id"]
            active = [c for c in active
                      if f - c["last"] <= (self.keep_moving if c["moved"] else self.keep_static)]
        # Az görülen aday (< min_obs) hakkında hareket kararı verilemez: şüpheli sayılmaz.
        static = {cid: (not mv) and seen.get(cid, 0) >= self.min_obs for cid, mv in moved.items()}
        return assign, {cid: not st for cid, st in static.items()}, carry if carry is not None else active

    def _hysteresis(self, frames, rows, weak, bad, players, anchor, tw) -> None:
        """Zayıf adayları ileri ve geri zincirle kabul eder (rows yerinde güncellenir)."""
        def trusted(r):
            return r is not None and not r["suspicious"] and r["source"] in ("detected", "hysteresis")

        def pick(f, ref):
            cands = weak.get(f)
            if not cands:
                return None
            reach = self.hyst_px + self.hyst_speed * min(abs(f - ref["frame"]), 12)
            best, best_d = None, math.inf
            for r in cands:
                d = math.hypot((r["x1"] + r["x2"]) / 2 - ref["x"], (r["y1"] + r["y2"]) / 2 - ref["y"])
                if d <= reach and d < best_d:
                    best, best_d = r, d
            return best

        def make(f, t, r):
            x, y = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
            owner = self._owner(x, y, players.get(f, []))
            return {"t": t, "frame": f, "x": x, "y": y, "conf": r["conf"], "source": "hysteresis",
                    "suspicious": False, "owner": owner, "owner_raw": owner, "candidate": -1}

        for order in (frames, frames[::-1]) if self.hyst_backward else (frames,):
            ref = anchor if (order is frames and anchor and not anchor["suspicious"]) else None
            run = 0
            for f, t in order:
                if f in bad:
                    ref, run = None, 0
                    continue
                cur = rows.get(f)
                if trusted(cur) and cur["source"] == "detected":
                    ref, run = cur, 0
                    continue
                if ref is None or abs(t - ref["t"]) > self.hyst_s or run >= self.hyst_max_run:
                    if cur is not None and trusted(cur):
                        ref = cur
                    continue
                if trusted(cur):                      # önceki geçişte doldurulmuş
                    ref, run = cur, run + 1
                    continue
                r = pick(f, ref)
                if r is not None:
                    rows[f] = make(f, t, r)
                    ref, run = rows[f], run + 1

    def process(self, tw, ctx) -> dict[str, list[dict[str, Any]]]:
        tables = tw.tables
        frames = sorted({(r["frame"], r["t"]) for r in tables.get("frames", [])})
        bad = {r["frame"] for r in tables.get("frame_quality", []) if not r["ok"]}
        cams = {r["frame"]: {"m": (r["a"], r["b"], r["tx"], r["c"], r["d"], r["ty"]),
                             "reset": r["reset"]} for r in tables.get("camera", [])}
        balls: dict[int, list[dict]] = {}
        weak: dict[int, list[dict]] = {}
        for r in tables.get("detections", []):
            if r["cls"] == "ball" and r["frame"] not in bad:
                (weak if r.get("weak") else balls).setdefault(r["frame"], []).append(r)
        players: dict[int, list[dict]] = {}
        for r in tables.get("tracks", []):
            players.setdefault(r["frame"], []).append(r)

        assign, moved, carry = self._track_candidates(
            frames, balls, cams, bad, ctx.state.get("ball_candidates"), tw.window.commit_end)
        ctx.state["ball_candidates"] = carry

        # 1) Her karede tek top: hareketli adaylar önce; önceki topa en yakın, yoksa en güvenli.
        rows: dict[int, dict] = {}
        anchor = ctx.state.get("ball_anchor")
        if anchor and anchor["t"] >= tw.window.start:
            anchor = None
        if anchor:
            # Önceki pencere adayı "kımıldamadı" sanmış olabilir; aday bu pencerede hareket
            # ettiyse çapa artık güvenilir. (Önceki pencerenin yazdığı satırlar değişmez.)
            susp = self.flag_static and not moved.get(anchor["candidate"], False)
            anchor = {**anchor, "suspicious": susp, "owner": -1 if susp else anchor["owner_raw"]}
        last = anchor if anchor and not anchor["suspicious"] else None
        stats = {"preferred_moving": 0}
        for f, t in frames:
            if f in bad:
                last = None
                continue
            cands = balls.get(f)
            if not cands:
                continue
            tagged = [(r, (not self.flag_static) or moved.get(assign.get((f, j)), False)
                       or self._near_player(r, players.get(f, [])))
                      for j, r in enumerate(cands)]
            mov = [r for r, mv in tagged if mv]
            pool = mov or [r for r, _ in tagged]
            susp = not mov
            if last and not last.get("suspicious") and t - last["t"] <= 0.5:
                c = min(pool, key=lambda r: math.hypot((r["x1"] + r["x2"]) / 2 - last["x"],
                                                       (r["y1"] + r["y2"]) / 2 - last["y"]))
            else:
                c = max(pool, key=lambda r: r["conf"])
            x, y = (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2
            owner = self._owner(x, y, players.get(f, []))
            row = {"t": t, "frame": f, "x": x, "y": y, "conf": c["conf"], "source": "detected",
                   "suspicious": susp, "owner": -1 if susp else owner, "owner_raw": owner,
                   "candidate": assign.get((f, cands.index(c)), -1)}
            rows[f] = row
            if tw.window.owns(t):
                stats["preferred_moving"] += bool(mov) and len(mov) < len(tagged)
            if not susp:
                last = row

        # 1b) Histerezis: boş / yalnız şüpheli karelerde zayıf adaylar (zincirleme güvenilir topa yakınsa).
        if self.hysteresis and weak:
            self._hysteresis(frames, rows, weak, bad, players, anchor, tw)

        # 2) Sahiplik boşluklarını doldur (şüpheli tespitler çapa olmaz).
        anchors = ([anchor] if anchor and not anchor["suspicious"] else []) + [
            rows[f] for f in sorted(rows) if rows[f]["source"] == "detected" and not rows[f]["suspicious"]]
        for a, b in zip(anchors, anchors[1:]):
            if b["frame"] - a["frame"] <= 1 or a["owner"] < 0 or a["owner"] != b["owner"]:
                continue
            if b["t"] - a["t"] > self.max_gap_s:
                continue
            if any(a["frame"] < f < b["frame"] for f in bad):
                continue
            n = b["frame"] - a["frame"]
            fills = 0
            for f, t in frames:
                if not a["frame"] < f < b["frame"] or rows.get(f, {}).get("source") == "hysteresis":
                    continue
                k = (f - a["frame"]) / n
                p = next((p for p in players.get(f, []) if p["track_id"] == a["owner"]), None)
                x, y = (p["foot_x"], p["foot_y"]) if p else (a["x"] + k * (b["x"] - a["x"]),
                                                             a["y"] + k * (b["y"] - a["y"]))
                # Doldurulan kare şüpheli bir tespitin (penaltı noktası) yerini alır.
                rows[f] = {"t": t, "frame": f, "x": x, "y": y, "conf": 0.0, "source": "possession",
                           "suspicious": False, "owner": a["owner"], "owner_raw": a["owner"],
                           "candidate": -1}
                fills += 1
            if fills and tw.window.owns(b["t"] - 1e-9):
                self.gaps_filled += 1

        out = [rows[f] for f in sorted(rows)]
        for r in out:
            if tw.window.owns(r["t"]):
                if r["source"] == "possession":
                    self.filled += 1
                elif r["source"] == "hysteresis":
                    pass
                elif r["suspicious"]:
                    self.suspicious += 1
                else:
                    self.detected += 1
        self.preferred_moving += stats["preferred_moving"]
        self.hysteresis_frames += sum(1 for r in out if r["source"] == "hysteresis" and tw.window.owns(r["t"]))

        # 3) Sonraki pencereye taşınacak çapa: sahiplik aralığındaki son gerçek tespit
        #    (şüpheli olsa bile; sonraki pencere adayın durumunu yeniden değerlendirir).
        owned = [r for r in out if r["source"] == "detected" and r["t"] < tw.window.commit_end]
        ctx.state["ball_anchor"] = owned[-1] if owned else anchor
        return {"ball": out}

    def summary(self, frames: int) -> dict[str, Any]:
        return {
            "params": self.params,
            "detected_frames": self.detected,          # güvenilir (hareketli aday) tespit
            "suspicious_frames": self.suspicious,      # yalnız sabit aday vardı, işaretlendi
            "filled_frames": self.filled,
            "hysteresis_frames": self.hysteresis_frames,
            "gaps_filled": self.gaps_filled,
            "preferred_moving_frames": self.preferred_moving,
            "ball_ratio_detected": round((self.detected + self.suspicious) / frames, 4) if frames else 0.0,
            "ball_ratio_trusted": round(self.detected / frames, 4) if frames else 0.0,
            "ball_ratio_with_fill": round((self.detected + self.filled) / frames, 4) if frames else 0.0,
        }
