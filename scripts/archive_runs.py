"""MOVES old runs under runs/ into runs/_archive/ (nothing is deleted). The newest N runs stay in place.

- Folders starting with "_" (e.g. _check: hand-placed screenshots, _archive, _leak) are left alone.
- Ordering: the timestamp at the end of the folder name (<clip>-YYYYMMDD-HHMMSS); otherwise the modification time.
- If the same name exists in the archive, -1, -2 ... is appended; nothing is overwritten.
- Note: reports may point to run folders; a moved run is found under runs/_archive/<name>.

Usage:
    python scripts/archive_runs.py                 # move all but the latest 5
    python scripts/archive_runs.py --keep 10 --dry-run
"""
import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path

STAMP = re.compile(r"-(\d{8}-\d{6})$")


def run_time(p: Path) -> float:
    m = STAMP.search(p.name)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").timestamp()
    return p.stat().st_mtime


def plan(runs: Path, keep: int) -> list[Path]:
    dirs = [p for p in runs.iterdir() if p.is_dir() and not p.name.startswith("_")]
    dirs.sort(key=run_time, reverse=True)
    return dirs[keep:]


def archive(runs: Path, keep: int = 5, dry_run: bool = False) -> list[tuple[Path, Path]]:
    dest_root = runs / "_archive"
    moves = []
    for src in plan(runs, keep):
        dst = dest_root / src.name
        k = 1
        while dst.exists():
            dst = dest_root / f"{src.name}-{k}"
            k += 1
        moves.append((src, dst))
        if not dry_run:
            dest_root.mkdir(exist_ok=True)
            shutil.move(str(src), str(dst))
    return moves


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--keep", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true", help="only print what would be moved")
    a = ap.parse_args()
    mv = archive(a.runs, a.keep, a.dry_run)
    for s, d in mv:
        print(f"{'(dry run) ' if a.dry_run else ''}{s} -> {d}")
    print(f"{len(mv)} runs {'would be moved' if a.dry_run else 'moved'}; the newest {a.keep} stay in place.")
