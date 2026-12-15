"""Compare pass detection with a hand-made list (precision / recall).

Ground-truth list: `configs/ground_truth/passes_<clip>.csv`. The rows are tied not to track numbers but to the
foot point (original pixels) in the kick and receive frames, so they stay usable even if tracking
changes and the track numbers shift.

Matching: the kick frame at most `--frame-tol` late or `--kick-early` early, the receive frame at most
`--frame-tol` early or `--receive-late` late (if the system could not detect the ball at that moment it
writes the kick earlier and the receive later);
the system's passer track at the kick frame and receiver track at the receive frame must be at most one box
height from the true position. `optional=1` rows (where it is unclear who touched it) count as neither right nor wrong.

Usage:
    python scripts/eval_passes.py runs/<run> configs/ground_truth/passes_<clip>.csv
"""
import argparse
import csv
import math

from futbol.io.sink import read_run_table


def position(track: dict, track_id: int, frame: int, max_gap: int = 12) -> tuple[float, float] | None:
    near = [(abs(f - frame), xy) for f, xy in track.get(track_id, {}).items() if abs(f - frame) <= max_gap]
    return min(near)[1] if near else None


def evaluate(found: list[dict], truth: list[dict], track: dict, frame_tol: int = 25,
             kick_early: int = 60, receive_late: int = 45) -> dict:
    """found: passes.csv rows; truth: the ground-truth list; track: {track: {frame: (foot x, y)}}."""
    pairs = []
    for i, e in enumerate(found):
        for j, g in enumerate(truth):
            kick, recv = int(g["kick_frame"]), int(g["receive_frame"])
            dk, dr = int(e["frame_start"]) - kick, int(e["frame_end"]) - recv
            if not -kick_early <= dk <= frame_tol or not -frame_tol <= dr <= receive_late:
                continue
            ok = True
            for who, frame, own, side in (("from_track", kick, "frame_start", "from"),
                                          ("to_track", recv, "frame_end", "to")):
                p = position(track, int(e[who]), frame) or position(track, int(e[who]), int(e[own]))
                gx, gy, h = float(g[f"{side}_x"]), float(g[f"{side}_y"]), float(g[f"{side}_h"])
                ok = ok and p is not None and math.hypot(p[0] - gx, p[1] - gy) <= max(h, 40.0)
            if ok:
                pairs.append((abs(dk) + abs(dr), i, j))
    used_e, used_g = {}, {}
    for _, i, j in sorted(pairs):
        if i not in used_e and j not in used_g:
            used_e[i], used_g[j] = j, i
    need = [j for j, g in enumerate(truth) if not int(g.get("optional") or 0)]
    tp = sum(j in need for j in used_g)
    fp = [i for i in range(len(found)) if i not in used_e]
    fn = [j for j in need if j not in used_g]
    return {"found": len(found), "truth": len(need), "tp": tp, "fp": len(fp), "fn": len(fn),
            "precision": round(tp / (tp + len(fp)), 3) if tp + len(fp) else None,
            "recall": round(tp / len(need), 3) if need else None,
            "fp_rows": fp, "fn_rows": fn, "matches": used_e}


def main() -> None:
    p = argparse.ArgumentParser(description="Accuracy of the pass list")
    p.add_argument("run")
    p.add_argument("truth")
    p.add_argument("--frame-tol", type=int, default=25)
    p.add_argument("--kick-early", type=int, default=60)
    p.add_argument("--receive-late", type=int, default=45)
    a = p.parse_args()
    found = list(csv.DictReader(open(f"{a.run}/passes.csv")))
    truth = list(csv.DictReader(open(a.truth)))
    t = read_run_table(a.run, "tracks")
    track: dict = {}
    for f, i, x, y in zip(t["frame"], t["track_id"], t["foot_x"], t["foot_y"]):
        track.setdefault(int(i), {})[int(f)] = (x, y)
    r = evaluate(found, truth, track, a.frame_tol, a.kick_early, a.receive_late)
    print(f"found {r['found']}, truth {r['truth']}: correct {r['tp']}, wrong {r['fp']}, "
          f"missed {r['fn']} | precision {r['precision']}, recall {r['recall']}")
    for i in r["fp_rows"]:
        e = found[i]
        print(f"  WRONG   frames {e['frame_start']}-{e['frame_end']}  track {e['from_track']} -> {e['to_track']}")
    for j in r["fn_rows"]:
        g = truth[j]
        print(f"  MISSED  frames {g['kick_frame']}-{g['receive_frame']}  {g['from_player']} -> {g['to_player']}")


if __name__ == "__main__":
    main()
