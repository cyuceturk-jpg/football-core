"""scripts/archive_runs.py: the newest N stay, '_' folders are left alone, a name clash is not overwritten."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "archive_runs", Path(__file__).parents[1] / "scripts" / "archive_runs.py")
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)


def test_archive_keeps_newest_and_skips_underscore(tmp_path):
    names = [f"clip-2026121{d}-0{h}0000" for d in range(3) for h in range(3)]   # 9 runs
    for n in names:
        (tmp_path / n).mkdir()
        (tmp_path / n / "report.json").write_text("{}")
    (tmp_path / "_check").mkdir()
    (tmp_path / "_archive").mkdir()
    (tmp_path / "_archive" / names[0]).mkdir()                 # clash: the same name already in the old archive

    dry = ar.archive(tmp_path, keep=5, dry_run=True)
    assert len(dry) == 4 and all((tmp_path / n).exists() for n in names)   # a dry run moves nothing

    moved = ar.archive(tmp_path, keep=5)
    kept = sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith("_"))
    assert kept == sorted(names)[-5:]
    assert (tmp_path / "_check").exists()
    assert (tmp_path / "_archive" / f"{names[0]}-1" / "report.json").exists()   # not overwritten
    assert len(moved) == 4
