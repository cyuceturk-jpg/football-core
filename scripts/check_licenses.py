"""Fail if an installed package is AGPL/GPL-3.0 or is on the banned list.

Looks only at the licence *metadata* (License-Expression, "License ::" classifiers, and the License
field when it is a short name). It does not search full licence texts: some wheels (for example SciPy)
embed the licence texts of bundled libraries in the License field, which would match by mistake.

Usage: python scripts/check_licenses.py
"""
from __future__ import annotations

import re
import sys
from importlib.metadata import distributions

BANNED = {"ultralytics", "ultralytics-thop", "yolov5"}
# AGPL in any version; GPL-3.0 but not LGPL.
BAD = re.compile(r"\bAGPL|GNU Affero|(?<!L)GPL[-\s]?v?3|(?<!Lesser )GNU General Public License v3", re.I)
SHORT_FIELD = 200  # a License field longer than this is licence text, not a name


def declared(dist) -> list[str]:
    m = dist.metadata
    out = [m.get("License-Expression") or ""]
    out += [c for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
    field = m.get("License") or ""
    if len(field) <= SHORT_FIELD and "\n" not in field.strip():
        out.append(field)
    return [s for s in out if s]


def main() -> int:
    bad = []
    for d in distributions():
        name = (d.metadata["Name"] or "").lower().replace("_", "-")
        if name in BANNED:
            bad.append(f"{name} {d.version}: banned package")
        hits = [s for s in declared(d) if BAD.search(s)]
        if hits:
            bad.append(f"{name} {d.version}: {hits}")
    for line in sorted(bad):
        print("FOUND", line)
    print("licence check:", "FAILED" if bad else "ok", f"({sum(1 for _ in distributions())} packages)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
