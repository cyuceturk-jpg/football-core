"""runs/ altındaki eski koşuları runs/_arsiv/ altına TAŞIR (silmez). En yeni N koşu yerinde kalır.

- "_" ile başlayan klasörlere (ör. _kontrol: elle konan ekran görüntüleri, _arsiv, _leak) dokunulmaz.
- Sıralama: klasör adının sonundaki zaman damgası (<klip>-YYYYMMDD-HHMMSS); yoksa değiştirilme zamanı.
- Arşivde aynı ad varsa sonuna -1, -2 ... eklenir; hiçbir şeyin üzerine yazılmaz.
- Dikkat: docs/ içindeki raporlar koşu klasörlerine yol veriyor; taşınan koşu runs/_arsiv/<ad> altında bulunur.

Kullanım:
    python scripts/archive_runs.py                 # son 5 hariç taşı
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
    dest_root = runs / "_arsiv"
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
    ap.add_argument("--dry-run", action="store_true", help="yalnız ne taşınacağını yaz")
    a = ap.parse_args()
    mv = archive(a.runs, a.keep, a.dry_run)
    for s, d in mv:
        print(f"{'(deneme) ' if a.dry_run else ''}{s} -> {d}")
    print(f"{len(mv)} koşu {'taşınacak' if a.dry_run else 'taşındı'}; en yeni {a.keep} yerinde.")
