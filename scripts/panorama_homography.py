"""Homography models for the fixed panorama, errors in metres: single H, H + one radial term, cylindrical.
Usage: python scripts/panorama_homography.py CLIP configs/homography/panorama.yaml OUT.jpg [N_POINTS]
The points file may carry `image_size: [width, height]` (default 4096 x 1084); the cylinder centre and the radial
centre come from it. `make_model(cfg)` builds the model named by the file's `model:` key.
Error = image point -> pitch metres (through the model) vs the known pitch coordinate. LOO = leave-one-out:
refit without the point, then predict it. N_POINTS: use only the first N points of the yaml.
Models (all map image -> pitch plane):
  single      : plain homography
  radial      : x_u = c + (x-c)(1 + k r^2) with r in half-widths, then homography (1 extra parameter k)
  cylindrical : panorama column -> azimuth (x-cx)/f, row -> (y-cy)/f on a unit cylinder; the ray is mapped to the
                pitch by a homography (extra parameters f and cy; cx is absorbed by the homography)."""
import json, sys
import cv2, numpy as np, yaml
from scipy.optimize import least_squares
from futbol.radar import pitch_lines, project

DEFAULT_SIZE = (4096, 1084)   # panorama size (width, height) when the points file has no image_size
def _h(v): return np.r_[v[:8], 1.0].reshape(3, 3)

class Single:
    name = "single_H"
    def __init__(self, size=DEFAULT_SIZE): pass
    def fit(self, ip, pp):
        H, _ = cv2.findHomography(ip, pp, 0); self.H = H / H[2, 2]; return self
    def to_pitch(self, ip): return project(self.H, ip)
    def to_image(self, pp): return project(np.linalg.inv(self.H), pp)

class Radial:
    name = "H_plus_radial"
    def __init__(self, size=DEFAULT_SIZE): self.C, self.F0 = np.array([size[0] / 2, size[1] / 2], float), size[0] / 2
    def _u(self, p, k): d = (p - self.C) / self.F0; return self.C + (p - self.C) * (1 + k * (d ** 2).sum(1, keepdims=True))
    def _inv(self, pu, k):
        p = pu.copy()
        for _ in range(40): p = p - (self._u(p, k) - pu) / (1 + 3 * k * (((p - self.C) / self.F0) ** 2).sum(1, keepdims=True))
        return p
    def fit(self, ip, pp):
        H0, _ = cv2.findHomography(ip, pp, 0); H0 /= H0[2, 2]
        r = lambda v: (project(_h(v[:8]), self._u(ip, v[8])) - pp).ravel()
        s = least_squares(r, np.r_[H0.ravel()[:8], 0.0], x_scale="jac"); self.v = s.x; return self
    def to_pitch(self, ip): return project(_h(self.v[:8]), self._u(ip, self.v[8]))
    def to_image(self, pp): return self._inv(project(np.linalg.inv(_h(self.v[:8])), pp), self.v[8])

class Cylinder:
    name = "cylindrical"
    def __init__(self, size=DEFAULT_SIZE, f0=2000.0):
        self.cx, self.cy0, self.f0 = size[0] / 2, size[1] / 2, f0   # f0, cy0: starting values of the fit
    def _plane(self, ip, f, cy):                      # pixel -> gnomonic coords of the cylinder ray
        th = (ip[:, 0] - self.cx) / f; v = (ip[:, 1] - cy) / f
        return np.c_[np.tan(th), v / np.cos(th)]
    def fit(self, ip, pp):
        f0, cy0 = self.f0, self.cy0
        H0, _ = cv2.findHomography(self._plane(ip, f0, cy0), pp, 0); H0 /= H0[2, 2]
        r = lambda v: (project(_h(v[:8]), self._plane(ip, v[8], v[9])) - pp).ravel()
        s = least_squares(r, np.r_[H0.ravel()[:8], f0, cy0], x_scale="jac"); self.v = s.x; return self
    def to_pitch(self, ip): return project(_h(self.v[:8]), self._plane(ip, self.v[8], self.v[9]))
    def to_image(self, pp):
        f, cy = self.v[8], self.v[9]; g = project(np.linalg.inv(_h(self.v[:8])), pp)
        th = np.arctan(g[:, 0]); return np.c_[self.cx + f * th, cy + f * g[:, 1] * np.cos(th)]

def errs(m, ip, pp): return np.hypot(*(m.to_pitch(ip) - pp).T)
MODELS = {"single": Single, "radial": Radial, "cylindrical": Cylinder}
def image_size(cfg): return tuple(cfg.get("image_size", DEFAULT_SIZE))
def make_model(cfg, name=None):
    """Unfitted model for a points file (`model:` key, default single); fit it with .fit(image_pts, pitch_pts)."""
    return MODELS[name or cfg.get("model", "single")](image_size(cfg))
def loo(cls, ip, pp, size=DEFAULT_SIZE):
    return np.array([float(errs(cls(size).fit(ip[np.arange(len(pp)) != i], pp[np.arange(len(pp)) != i]), ip[i:i+1], pp[i:i+1])[0]) for i in range(len(pp))])

if __name__ == "__main__":
    clip, cfgp, out = sys.argv[1:4]
    cfg = yaml.safe_load(open(cfgp)); n = int(sys.argv[4]) if len(sys.argv) > 4 else len(cfg["points"])
    pts = cfg["points"][:n]
    ip = np.array([p["image"] for p in pts], float); pp = np.array([p["pitch"] for p in pts], float)
    res, fitted = {"n_points": n}, {}
    size = image_size(cfg)
    for cls in (Single, Radial, Cylinder):
        m = cls(size).fit(ip, pp); e = errs(m, ip, pp); l = loo(cls, ip, pp, size); fitted[cls.name] = m
        res[cls.name] = dict(params=[round(float(v), 4) for v in getattr(m, "v", [])[8:]], fit_median_m=round(float(np.median(e)), 2),
                             fit_max_m=round(float(e.max()), 2), loo_median_m=round(float(np.median(l)), 2), loo_max_m=round(float(l.max()), 2),
                             per_point_loo_m=[round(float(v), 2) for v in l])
    json.dump(res, open(out.replace(".jpg", ".json"), "w"), indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "per_point_loo_m"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
    print("cyl LOO per point", res["cylindrical"]["per_point_loo_m"])
    cap = cv2.VideoCapture(clip); cap.set(1, cfg.get("frame", 0)); _, im = cap.read()
    for m, col in ((fitted["cylindrical"], (255, 255, 0)), (fitted["H_plus_radial"], (255, 0, 255))):   # cyan: cylindrical, magenta: radial
        for line in pitch_lines(cfg["pitch_length"], cfg["pitch_width"]):
            dense = np.concatenate([np.linspace(a, b, 40) for a, b in zip(line[:-1], line[1:])])
            cv2.polylines(im, [m.to_image(dense).astype(np.int32)], False, col, 2, cv2.LINE_AA)
    for i, p in enumerate(ip, 1):
        cv2.circle(im, tuple(int(v) for v in p), 12, (0, 255, 255), 3)
        for c, t in (((0, 0, 0), 4), ((0, 255, 255), 2)):
            cv2.putText(im, str(i), (int(p[0]) + 14, int(p[1]) - 12), 0, 1.6, c, t)
    cv2.imwrite(out, cv2.resize(im, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
