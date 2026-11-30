"""EduRescue - self-test of the Phase 4 test-reporting logic (needs only pandas; no plotly, no browser).

Run:  python test_phase4_status_logic.py
Proves: skipped/blocked tests are never counted as passed, and a missing map file is detected as a FAILED test.
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from src.phase4_checks import PASSED, FAILED, SKIPPED, BLOCKED, Results, browser_tests_not_run, package_tests, summary_line

MAPS = Path(__file__).parent / "reports" / "phase4" / "maps"
checks = []


def check(name, cond):
    checks.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name)


# 1. status accounting
R = Results()
R.add("A", "x", "executed true", True)
R.add("B", "x", "executed false", False)
R.skip("C", "x", "skipped", "because")
R.block("D", "x", "blocked", "because")
c = R.counts(); d = R.df()
check("one passed, one failed, one skipped, one blocked", (c[PASSED], c[FAILED], c[SKIPPED], c[BLOCKED], c["total"]) == (1, 1, 1, 1, 4))
check("'passed' column is True only for PASSED rows", d.passed.tolist() == [True, False, False, False])
check("summary line lists all four statuses", summary_line(c) == "1 passed, 1 failed, 1 skipped, 1 blocked (of 4 tests)")

# 2. browser tests that did not run are SKIPPED / BLOCKED, never passed
R2 = Results()
for kind, mode in (("exact_year", 2020), ("latest", None)):
    spec = SimpleNamespace(map_id="X", indicator_id="lays", year=mode, mode=kind)
    browser_tests_not_run(R2, spec, SKIPPED, "--no-browser")
    browser_tests_not_run(R2, spec, BLOCKED, "no chromium")
c2 = R2.counts()
check("browser tests not run: 0 passed", c2[PASSED] == 0 and c2[FAILED] == 0)
check("exact-year map has 5 browser tests, latest map has 6 (x2 statuses = 22)", c2[SKIPPED] + c2[BLOCKED] == 22)

# 3. the missing-map check really detects absent files (uses the real index.html and the real maps folder)
stems = sorted({l[:-5] for l in re.findall(r"href='([^']+\.html)'", (MAPS / "index.html").read_text(encoding="utf-8"))})
specs = [SimpleNamespace(file_stem=s) for s in stems]
R3 = Results(); package_tests(R3, MAPS, specs, screenshots_regenerated=False)
t3 = R3.df().set_index("test_id")
present = sum((MAPS / f"{s}.html").is_file() for s in stems)
print(f"      maps folder holds {present}/{len(stems)} map HTML files")
if present == len(stems):
    check("complete folder: PKG-1 and PKG-4 PASSED", t3.loc["PKG-1", "status"] == PASSED and t3.loc["PKG-4", "status"] == PASSED)
else:
    check("incomplete folder: PKG-1 is FAILED (missing files detected)", t3.loc["PKG-1", "status"] == FAILED)
    check("incomplete folder: PKG-4 is FAILED (broken index links detected)", t3.loc["PKG-4", "status"] == FAILED)
check("PKG-5 is SKIPPED, not passed, when screenshots were not regenerated", t3.loc["PKG-5", "status"] == SKIPPED)

ok = all(v for _, v in checks)
print(f"\n{sum(v for _, v in checks)}/{len(checks)} self-checks passed")
sys.exit(0 if ok else 1)
