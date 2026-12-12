"""Takım ayrımı: forma rengi kümeleme -> takım A (0) / takım B (1) / diğer (2: hakem, kaleci, antrenör).

Uyarlama ve atıf: yapı (oyuncu kırpıntısı -> öznitelik -> kümeleme, önce `fit` sonra `predict`)
Roboflow `sports` reposundaki `sports/common/team.py` (TeamClassifier, MIT Lisansı,
Copyright (c) 2024 Roboflow) örnek alınarak yazıldı. Orijinal SigLIP görüntü modeli + UMAP +
KMeans kullanır; burada model yerine ucuz bir renk özniteliği ve numpy k-means var (yeni
bağımlılık yok, kare başına < 1 ms). Kod satırı kopyalanmadı.

1) Öznitelik (kare aşaması, `TeamFeatureStage`): her izin kutusundan gövde kırpıntısı
   (genişliğin orta %50'si, yüksekliğin %15-50'si), çim yeşili pikseller atılır, kalan
   piksellerin Lab medyanı. `appearance` tablosuna yazılır.
2) Kümeleme (pencere aşaması, `TeamStage`): ilk yeterli pencerede iz başına medyan renk
   üzerinde ağırlıklı k-means (k=4). Merkezleri birbirine `merge_dist`'ten yakın kümeler
   birleştirilir (bir takım iki kümeye bölünmüş olabilir); en ağır iki küme takım A ve B,
   gerisi "diğer". Merkezler `ctx.state` ile sonraki pencerelere taşınır: A/B adları maç
   boyunca değişmez.
3) Atama: her karenin rengi en yakın takım merkezine, uzaklık `other_dist`'ten büyükse
   "diğer"e oy verir.
   - `team_frames` tablosu (asıl kullanılacak): kare başına takım, iz içinde ±`smooth_s`
     kayan çoğunlukla (tek karelik örtüşme/karışma kararı değiştirmez).
   - `teams` tablosu: iz başına, pencereler boyunca biriken oyların çoğunluğu (özet).
   - `team_switches` tablosu: iz içinde takım değişimi (iki yanı da >= `min_switch_s`):
     takipçinin iki oyuncuyu karıştırdığı (ID switch) şüphesi. Ölçüm: kaleci klibinde iz 0
     ilk ~7,5 sn beyaz, sonra koyu formalı (docs/09).

Uzaklık: L (aydınlık) ekseni 0,3 ile çarpılır; gölge/güneş farkı renk farkından az sayılsın.
Bilinen sınırlar: iki takımın forması benzer renkteyse (ör. ikisi de koyu) ayrım zayıflar;
kaleci "diğer" sayılır (takımına bağlanmaz); antrenör de renginden "diğer" olur.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from futbol.frame_filter import grass_mask
from futbol.io.source import Frame

TEAM_A, TEAM_B, OTHER, UNKNOWN = 0, 1, 2, -1
# Lab eksen ağırlıkları. L (aydınlık) x 0,3: kaleci klibinde lacivert forma gölgede L 80-135
# arasında oynuyor; 0,5 ile "diğer"e kayıyordu (iz içi değişim 11 -> 6, docs/09).
_W = np.array([0.3, 1.0, 1.0])


def torso_color(image: np.ndarray, box: tuple[float, float, float, float]) -> tuple[np.ndarray, int] | None:
    """RGB karede (kutu kare pikselinde) gövde kırpıntısının Lab medyanı ve piksel sayısı."""
    import cv2

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = image.shape[:2]
    xa, xb = int(max(0, x1 + 0.25 * w)), int(min(W, np.ceil(x2 - 0.25 * w)))
    ya, yb = int(max(0, y1 + 0.15 * h)), int(min(H, np.ceil(y1 + 0.5 * h)))
    if xb - xa < 1 or yb - ya < 1:
        return None
    crop = np.ascontiguousarray(image[ya:yb, xa:xb])
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    grass = grass_mask(hsv)
    px = lab[~grass]
    if len(px) < 4:
        return None
    return np.median(px, axis=0).astype(np.float32), int(len(px))


def _dist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(N,3) ile (K,3) arası ağırlıklı Öklid uzaklığı -> (N,K)."""
    return np.sqrt((((x[:, None, :] - c[None, :, :]) * _W) ** 2).sum(-1))


def weighted_kmeans(x: np.ndarray, w: np.ndarray, k: int, iters: int = 50, restarts: int = 8,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ağırlıklı k-means (k-means++ başlangıç, birkaç yeniden başlatma). (merkezler, etiketler)."""
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    best = (np.inf, None, None)
    for _ in range(restarts):
        c = [x[rng.choice(len(x), p=w / w.sum())]]
        for _ in range(1, k):
            d2 = _dist(x, np.array(c)).min(1) ** 2 * w
            c.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
        c = np.array(c, np.float64)
        for _ in range(iters):
            lab = _dist(x, c).argmin(1)
            new = np.array([np.average(x[lab == j], 0, w[lab == j]) if (lab == j).any() else c[j]
                            for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        lab = _dist(x, c).argmin(1)
        inertia = float((_dist(x, c)[np.arange(len(x)), lab] ** 2 * w).sum())
        if inertia < best[0]:
            best = (inertia, c, lab)
    return best[1], best[2]


def fit_teams(x: np.ndarray, w: np.ndarray, k: int = 4, merge_dist: float = 20.0
              ) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """İz renklerinden takım A/B merkezlerini bulur. (2x3 merkez, kümelerin özeti)."""
    c, lab = weighted_kmeans(x, w, k)
    # Yakın kümeleri birleştir (bir takım ışık/gölge yüzünden ikiye bölünmüş olabilir).
    groups = [[j] for j in range(len(c))]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ci = np.average(c[groups[i]], 0, [w[lab == g].sum() for g in groups[i]])
                cj = np.average(c[groups[j]], 0, [w[lab == g].sum() for g in groups[j]])
                if _dist(ci[None], cj[None])[0, 0] < merge_dist:
                    groups[i] += groups.pop(j)
                    merged = True
                    break
            if merged:
                break
    clusters = []
    for g in groups:
        m = np.isin(lab, g)
        if not m.any():
            continue
        clusters.append({"center": np.average(x[m], 0, w[m]), "weight": float(w[m].sum()),
                         "tracks": int(m.sum())})
    clusters.sort(key=lambda d: -d["weight"])
    if len(clusters) < 2:
        raise ValueError("iki takım ayrılamadı (tek renk kümesi)")
    centers = np.array([clusters[0]["center"], clusters[1]["center"]])
    # A/B sırası kararlı olsun: daha açık renkli forma A.
    if centers[1, 0] > centers[0, 0]:
        centers = centers[::-1].copy()
    return centers, clusters


def assign(x: np.ndarray, centers: np.ndarray, other_dist: float,
           others: np.ndarray | None = None) -> np.ndarray:
    """Her renk için 0 (A), 1 (B) ya da 2 (diğer).

    others: takım dışı küme merkezleri (hakem, kaleci, antrenör). Renk bunlardan birine en
    yakın takım merkezinden daha yakınsa "diğer" olur (kenarda kesilen yan hakemin soluk sarısı
    lacivert takıma eşik altında yaklaşabiliyordu; docs/09 gece 2).
    """
    d = _dist(x, centers)
    lab = d.argmin(1)
    near = d.min(1)
    lab[near > other_dist] = OTHER
    if others is not None and len(others):
        lab[_dist(x, others).min(1) < near] = OTHER
    return lab


class TeamFeatureStage:
    """Takipten sonra: her iz için gövde rengi (`appearance` tablosu)."""
    name = "team_feature"

    def __init__(self, scale: tuple[float, float]) -> None:
        self.sx, self.sy = scale

    def process(self, frame: Frame, ctx) -> dict[str, list[dict[str, Any]]]:
        rows = []
        if not ctx.state.get("frame_ok", True):
            return {}
        for r in ctx.state.get("tracks") or []:
            if r["frame"] != frame.index:
                continue
            box = (r["x1"] / self.sx, r["y1"] / self.sy, r["x2"] / self.sx, r["y2"] / self.sy)
            res = torso_color(frame.image, box)
            if res is None:
                continue
            lab, n = res
            rows.append({"t": frame.t, "frame": frame.index, "track_id": r["track_id"],
                         "L": float(lab[0]), "a": float(lab[1]), "b": float(lab[2]), "n": n})
        return {"appearance": rows} if rows else {}


class TeamStage:
    """Pencere aşaması: takım merkezlerini öğrenir (ilk pencere), iz başına oy biriktirir."""
    name = "team"

    def __init__(self, k: int = 4, merge_dist: float = 20.0, other_dist: float = 22.0,
                 min_frames: int = 10, min_tracks: int = 6, forget_s: float = 60.0,
                 smooth_s: float = 1.0, min_switch_s: float = 1.0, use_other_clusters: bool = True,
                 referee_role_other: bool = True, ambiguous_margin: float = 16.0) -> None:
        self.referee_role_other = referee_role_other
        self.ambiguous_margin = ambiguous_margin   # 0: kural kapalı
        self.smooth_s = smooth_s
        self.use_other_clusters = use_other_clusters
        self.min_switch_s = min_switch_s
        self.switches = 0          # A <-> B: kimlik değişimi (ID switch) şüphesi
        self.switches_other = 0    # takım <-> diğer: renk belirsizliği ya da hakem/oyuncu karışması
        self.k = k
        self.merge_dist = merge_dist
        self.other_dist = other_dist
        self.min_frames = min_frames
        self.min_tracks = min_tracks
        self.forget_s = forget_s
        self.params = {"k": k, "merge_dist": merge_dist, "other_dist": other_dist,
                       "min_frames": min_frames, "min_tracks": min_tracks,
                       "use_other_clusters": use_other_clusters, "referee_role_other": referee_role_other,
                       "ambiguous_margin": ambiguous_margin}
        self.clusters: list[dict[str, Any]] = []
        self.counts = {TEAM_A: 0, TEAM_B: 0, OTHER: 0}

    def process(self, tw, ctx) -> dict[str, list[dict[str, Any]]]:
        rows = tw.tables.get("appearance", [])
        if not rows:
            return {}
        tid = np.array([r["track_id"] for r in rows])
        x = np.array([[r["L"], r["a"], r["b"]] for r in rows], np.float64)
        t = np.array([r["t"] for r in rows])

        centers = ctx.state.get("team_centers")
        if centers is None:
            ids, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
            med = np.array([np.median(x[inv == i], 0) for i in range(len(ids))])
            ok = cnt >= self.min_frames
            if ok.sum() < self.min_tracks:
                return {}             # henüz yeterli iz yok; sonraki pencerede dene
            try:
                centers, self.clusters = fit_teams(med[ok], cnt[ok].astype(float), self.k,
                                                   self.merge_dist)
            except ValueError:
                return {}
            ctx.state["team_centers"] = centers
            ctx.state["team_other_centers"] = (
                np.array([c["center"] for c in self.clusters[2:]]) if self.use_other_clusters else None)

        # Oylar: yalnız bu pencerenin sahiplik aralığındaki kareler (örtüşme iki kez sayılmasın).
        votes: dict[int, list[float]] = ctx.state.setdefault("team_votes", {})
        lab = assign(x, centers, self.other_dist, ctx.state.get("team_other_centers"))
        if self.referee_role_other:
            # Rol sınıflı modelde izin çoğunluk rolü "referee" ise renk ne derse desin "diğer":
            # uzak yan hakem (30-40 px) rengi A/B arasında gidip geliyordu (docs/13).
            votes_role: dict[int, list[int]] = {}
            for r in tw.tables.get("tracks", []):
                v = votes_role.setdefault(int(r["track_id"]), [0, 0])
                v[0] += r.get("role") == "referee"
                v[1] += 1
            ref = {i for i, (n, m) in votes_role.items() if m and n / m >= 0.5}
            if ref:
                lab = np.where(np.isin(tid, list(ref)), OTHER, lab)
        # Belirsiz renk: A ve B merkezine neredeyse eşit uzaklık (gölge/ışık kayması). Bu karelerde iz
        # kendi çoğunluk takımını korur; aksi halde iz içi A<->B değişimi (kimlik karışması) olarak
        # sayılıyordu (docs/13). Net bir renk değişimi (gerçek takas) etkilenmez.
        ambiguous = np.zeros(len(lab), bool)
        if self.ambiguous_margin > 0:
            dd = _dist(x, centers)
            ambiguous = (lab != OTHER) & (np.abs(dd[:, 0] - dd[:, 1]) < self.ambiguous_margin)

        owned = np.array([tw.window.owns(v) for v in t])
        for i, l, tt in zip(tid[owned], lab[owned], t[owned]):
            v = votes.setdefault(int(i), [0.0, 0.0, 0.0, tt])
            v[int(l)] += 1
            v[3] = max(v[3], tt)
        out = []
        for i in np.unique(tid):
            v = votes.get(int(i))
            if v is None:
                continue
            team = int(np.argmax(v[:3]))
            n = sum(v[:3])
            # t = izin şimdiye kadar görüldüğü son an: satırı o anın sahibi pencere yazar.
            out.append({"t": v[3], "track_id": int(i), "team": team, "votes": int(n),
                        "share": round(v[team] / n, 3) if n else 0.0})
        for r in out:
            if tw.window.owns(r["t"]):
                self.counts[r["team"]] += 1

        # Kare başına takım: iz içinde ±smooth_s kayan çoğunluk; takım değişimleri.
        frames = np.array([r["frame"] for r in rows])
        per_frame, switches = [], []
        for i in np.unique(tid):
            idx = np.where(tid == i)[0]
            idx = idx[np.argsort(t[idx])]
            ti, li = t[idx], lab[idx].copy()
            amb = ambiguous[idx]
            if amb.any() and (~amb).any():
                li[amb] = np.bincount(li[~amb], minlength=3).argmax()
            lo = np.searchsorted(ti, ti - self.smooth_s, "left")
            hi = np.searchsorted(ti, ti + self.smooth_s, "right")
            cum = np.zeros((len(li) + 1, 3))
            cum[1:] = np.cumsum(np.eye(3)[li], 0)
            sm = np.argmax(cum[hi] - cum[lo], 1)
            for j, team in zip(idx, sm):
                if tw.window.owns(t[j]):
                    per_frame.append({"t": float(t[j]), "frame": int(frames[j]), "track_id": int(i),
                                      "team": int(team)})
            # Bölümler: aynı takımın ardışık kareleri; kısa bölümler (< min_switch_s) atlanır.
            segs = []
            start = 0
            for j in range(1, len(sm) + 1):
                if j == len(sm) or sm[j] != sm[start]:
                    if ti[j - 1] - ti[start] >= self.min_switch_s:
                        segs.append((int(sm[start]), ti[start], ti[j - 1]))
                    start = j
            for (a, _, ea), (b, sb, _) in zip(segs, segs[1:]):
                if a != b and tw.window.owns(sb):
                    switches.append({"t": float(sb), "track_id": int(i), "from_team": a, "to_team": b,
                                     "gap_s": round(float(sb - ea), 3)})
        ab = sum({s["from_team"], s["to_team"]} == {TEAM_A, TEAM_B} for s in switches)
        self.switches += ab
        self.switches_other += len(switches) - ab
        # Uzun süredir görülmeyen izlerin oylarını unut (bellek sınırlı kalsın).
        horizon = tw.window.end - self.forget_s
        for i in [i for i, v in votes.items() if v[3] < horizon]:
            del votes[i]
        res = {"teams": out, "team_frames": per_frame}
        if switches:
            res["team_switches"] = switches
        return res

    def summary(self) -> dict[str, Any]:
        return {"params": self.params,
                "tracks_by_team": {"A": self.counts[TEAM_A], "B": self.counts[TEAM_B],
                                   "other": self.counts[OTHER]},
                "switch_suspects": self.switches,
                "switch_team_other": self.switches_other,
                "clusters": [{"center_Lab": [round(float(v), 1) for v in c["center"]],
                              "weight": c["weight"], "tracks": c["tracks"]} for c in self.clusters]}
