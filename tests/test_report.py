"""Match report helpers (report.py)."""
import json

import numpy as np

from futbol.report import SPRINT_MS, T, TEXT, _sprints, load_measured, num


def test_sprint_counts_only_long_fast_runs():
    fps = 25.0
    t = np.arange(0, 12, 1 / fps)
    x = np.zeros_like(t)
    fast = (t >= 2) & (t < 4.5)                 # 8 m/s for 2.5 s
    x = np.cumsum(np.where(fast, 8.0 / fps, 1.0 / fps))
    n, dist = _sprints(t, np.c_[x, np.zeros_like(x)], fps)
    assert n == 1 and 14 < dist < 22
    blip = np.cumsum(np.where((t >= 2) & (t < 2.4), 8.0 / fps, 1.0 / fps))   # 0.4 s: does not count as a sprint
    assert _sprints(t, np.c_[blip, np.zeros_like(blip)], fps)[0] == 0
    assert SPRINT_MS * 3.6 > 25


def test_texts_are_in_one_dictionary_for_both_languages():
    assert set(TEXT["tr"]) == set(TEXT["en"])      # every key exists in both languages
    assert "63" in T("poss_cov", "tr", cov=63, n=470) and "Frames with" in T("poss_cov", "en", cov=63, n=470)
    assert "<span" not in T("poss_cov", "en", cov=63, n=470)       # one language per file, no span pairs
    assert num(12.34, 1, "tr") == "12,3" and num(12.34, 1, "en") == "12.3"
    assert "0,4" in T("lim_h", "tr", med=0.4, mx=3.5) and "0.4" in T("lim_h", "en", med=0.4, mx=3.5)


def test_measured_is_read_from_json_or_reported_as_not_measured(tmp_path):
    assert load_measured(None) is None and load_measured(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"ball_wrong": 1}))
    assert load_measured(bad) is None                      # incomplete file counts as not measured
    ok = tmp_path / "m.json"
    ok.write_text(json.dumps({"ball_wrong": 3, "ball_total": 50, "ball_found": 40}))
    assert load_measured(ok) == {"ball_wrong": 3, "ball_total": 50, "ball_found": 40}
    assert "6%" in T("lim_ball", "en", wrong=6, w=3, n=50, f=40) and "50" in T("lim_ball", "en", wrong=6, w=3, n=50, f=40)
    assert "not measured" in T("lim_ball_none", "en")


def test_report_options_defaults_keep_broadcast_behaviour_and_texts_are_not_mutated():
    from futbol.report import LANGS, ReportOptions, linkify, merged_texts
    o = ReportOptions()
    assert (o.source_note, o.speed_fn, o.sprint_fn, o.ball_to_pitch, o.extra_limits) == (None, None, None, None, ())
    assert o.sprint_ms == SPRINT_MS and merged_texts(None) == {lg: TEXT[lg] for lg in LANGS}
    before = TEXT["en"]["title"]
    m = merged_texts(ReportOptions(texts={"en": {"title": "Custom"}}))
    assert m["en"]["title"] == "Custom" and TEXT["en"]["title"] == before and m["tr"] == TEXT["tr"]
    assert "Custom" in T("title", "en", m)


def test_linkify_escapes_and_keeps_trailing_punctuation_outside_the_link():
    from futbol.report import linkify
    out = linkify("See <b> (https://example.org/a/b), and https://example.org/c.")
    assert '<a href="https://example.org/a/b">' in out and '<a href="https://example.org/c">' in out
    assert "&lt;b&gt;" in out and "),</a>" not in out


def test_build_report_refuses_one_file_name_for_two_languages(tmp_path):
    import pytest
    from futbol.report import build_report
    with pytest.raises(ValueError):
        build_report(tmp_path, out=tmp_path / "r.html")


def test_track_heat_panel_is_embedded_and_rounded():
    import json
    import re

    from futbol import colors
    from futbol.report import TRACK_HZ, _track_heat_panel

    d = {"fps": 25.0, "radar": {"frame": [0, 5, 6, 10, 11], "track_id": [7] * 5,
                                "px": [10.04, 20.0, 99.0, 30.26, -5.0], "py": [5.0, 6.0, 7.0, 8.0, 9.0]}}
    html_ = _track_heat_panel(d, [{"track": 7, "team": 0}], lambda k, **kw: k if k != "trk_title" else "Track heat map (track {n})",
                              colors.get_palette())
    data = json.loads(re.search(r'id="tkdata">(.*?)</script>', html_).group(1))
    assert TRACK_HZ == 5 and data["tracks"]["7"] == [100, 50, 200, 60, 303, 80]   # every 5th frame, in 0.1 m units, in-pitch only
    assert data["title"] == "Track heat map (track {n})" and "http" not in html_
