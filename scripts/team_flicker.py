"""Team-label flicker per track, stored team_frames vs the voted labels (futbol.team_vote).

Usage: python scripts/team_flicker.py RUN_DIR [--config configs/panorama.yaml] [--start 7.6 --seconds 10] [--list]
Counts, per track, how often the per-frame team label changes ("change" = two consecutive frames of a track with
different labels); with --list prints every change of the stored labels with the frame, the distance to the nearest
other player (radar, metres) and the largest box IoU with another box. Also compares the track-level team (majority
of the frame labels, as futbol.stats uses it): any track whose team differs is listed. Manual overrides apply to both."""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futbol.config import Config
from futbol.io.sink import read_run_table
from futbol.overrides import apply_team_frames, sync
from futbol.radar import excluded_track_ids
from futbol.team_vote import max_iou, team_frames_voted


def seqs(tf):
    s = {}
    for f, i, t in zip(tf["frame"], tf["track_id"], tf["team"]):
        s.setdefault(int(i), {})[int(f)] = int(t)
    return s


def changes(tf, skip):
    out = []
    for i, d in sorted(seqs(tf).items()):
        if i in skip:
            continue
        fs = sorted(d)
        out += [(i, b, d[a], d[b]) for a, b in zip(fs, fs[1:]) if d[a] != d[b]]
    return out


def track_team(tf, skip):
    return {i: int(np.bincount([t for t in d.values() if t >= 0] or [0]).argmax()) for i, d in seqs(tf).items() if i not in skip}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path); ap.add_argument("--config", default="configs/panorama.yaml")
    ap.add_argument("--start", type=float, default=7.6); ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    sync(a.run, a.config)
    v = Config.load(a.config).team_vote
    radar = read_run_table(a.run, "radar")
    fps = max(radar["frame"]) / max(radar["t"])
    skip = excluded_track_ids(a.run)
    stored = apply_team_frames(a.run, read_run_table(a.run, "team_frames"))
    voted = apply_team_frames(a.run, team_frames_voted(a.run, v.window_s, v.switch_share, v.overlap_iou))
    f0, f1 = a.start * fps, (a.start + a.seconds) * fps
    print(f"vote: window ±{v.window_s:g} s, switch share > {v.switch_share:g}, overlap IoU > {v.overlap_iou:g}")
    pos = {}
    for f, i, x, y in zip(radar["frame"], radar["track_id"], radar["px"], radar["py"]):
        pos.setdefault(int(f), {})[int(i)] = (x, y)
    iou = max_iou(a.run)

    def near(i, f, metres=1.5):        # another player within `metres` (radar) or an overlapping box (IoU > 0.3)
        me = pos.get(f, {}).get(i)
        close = me is not None and any(np.hypot(me[0] - q[0], me[1] - q[1]) < metres
                                       for j, q in pos[f].items() if j != i and j not in skip)
        return close or iou.get((f, i), 0.0) > v.overlap_iou

    print(f"{'':10}{'changes':>9}{'tracks':>8}{'near*':>7}   {'GIF window':>10}{'tracks':>8}{'near*':>7}")
    for name, tf in (("stored", stored), ("voted", voted)):
        ch = changes(tf, skip); w = [c for c in ch if f0 <= c[1] < f1]
        print(f"{name:10}{len(ch):9d}{len({c[0] for c in ch}):8d}{sum(near(c[0], c[1]) for c in ch):7d}   "
              f"{len(w):10d}{len({c[0] for c in w}):8d}{sum(near(c[0], c[1]) for c in w):7d}")
    print("* near: another player within 1.5 m or an overlapping box at the frame of the change")
    s, q = track_team(stored, skip), track_team(voted, skip)
    diff = {i: (s[i], q[i]) for i in s if i in q and s[i] != q[i]}
    print("track-level team (majority of frame labels) differs on", len(diff), "of", len(s), "tracks", diff or "")
    sd, qd = seqs(stored), seqs(voted)
    nd = sum(1 for i in sd for f in sd[i] if i not in skip and qd.get(i, {}).get(f, sd[i][f]) != sd[i][f])
    print("frame labels that differ stored vs voted:", nd, "of", sum(len(d) for i, d in sd.items() if i not in skip))
    if a.list:
        print("stored changes: track frame(t) from->to | nearest other (m, id) | max IoU")
        for i, f, p, n in changes(stored, skip):
            me = pos.get(f, {}).get(i); near = min(((np.hypot(me[0] - q[0], me[1] - q[1]), j) for j, q in pos[f].items()
                                                  if j != i and j not in skip), default=None) if me else None
            tag = "*" if f0 <= f < f1 else " "
            print(f"{tag}{i:4d} {f:5d} ({f / fps:5.1f}s) {p}->{n} | " + (f"{near[0]:5.1f} m (id {near[1]})" if near else "-") +
                  f" | {iou.get((f, i), 0):.2f}")


if __name__ == "__main__":
    main()
