"""EduRescue - self-test of the Phase 3 reproduction comparison (needs only pandas; no internet).

Run:  python test_phase3_reproduction_compare.py
Uses COPIES of the approved files in a temporary folder. Proves that:
  * Windows line endings (CRLF) are accepted as equivalent, and nothing else is;
  * a changed value, missing/extra row, reordered rows, duplicated row, changed header, missing value turned into 0,
    BOM/encoding change, missing file and extra file are all detected as real differences.
"""
import shutil
import sys
import tempfile
from pathlib import Path

from src.phase4_checks import ACCEPTED_REPRO, DIFFERENT, EXTRA, IDENTICAL, LINE_ENDINGS_ONLY, MISSING, compare_phase3_outputs

APPROVED = Path(__file__).parent / "data" / "processed"
TARGET = "latest_observations_wide.csv"
checks = []


def check(name, cond):
    checks.append(bool(cond)); print(("PASS  " if cond else "FAIL  ") + name)


def fresh():
    d = Path(tempfile.mkdtemp(prefix="p3cmp_")); shutil.copytree(APPROVED, d / "r"); return d, d / "r"


def status_of(reg, name=TARGET):
    return compare_phase3_outputs(APPROVED, reg).set_index("file").loc[name, "status"]


def mutate(fn):
    d, reg = fresh()
    try:
        fn(reg / TARGET); return status_of(reg)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def edit_text(f, func):
    f.write_bytes(func(f.read_bytes().decode("utf-8")).encode("utf-8"))


before = {p.name: p.read_bytes() for p in APPROVED.iterdir() if p.is_file()}

# 1. exact copy -> all IDENTICAL
d, reg = fresh(); a = compare_phase3_outputs(APPROVED, reg)
check("exact copy: all files IDENTICAL", (a.status == IDENTICAL).all() and len(a) == 19)
# 2. whole folder converted to Windows CRLF -> all accepted as line-endings-only
for f in reg.iterdir():
    if f.name != ".gitkeep":
        f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
a = compare_phase3_outputs(APPROVED, reg)
check("all 19 files converted to CRLF: every file EQUIVALENT - line endings only", (a.status == LINE_ENDINGS_ONLY).all() and len(a) == 19)
check("CRLF case: strict SHA-256 differs for all 19 (the symptom seen on Windows)", (a.strict_sha256_equal == False).all())
check("CRLF case: CSV cell comparison finds 0 different cells", all(x == 0 for x in a[a.file.str.endswith(".csv")].cells_different))
shutil.rmtree(d, ignore_errors=True)

# 3. real differences must NOT be accepted
check("changed value is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t.replace("\n", "\nX_", 1).replace("X_", "", 1) if False else t.replace(t.split("\n")[1].split(",")[1], "ZZZ", 1))) == DIFFERENT)
check("deleted data row is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: "\n".join(t.split("\n")[:5] + t.split("\n")[6:]))) == DIFFERENT)
check("extra data row is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t + t.split("\n")[1] + "\n")) == DIFFERENT)
check("duplicated row (count change) is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t.replace("\n", "\n" + t.split("\n")[1] + "\n", 1))) == DIFFERENT)
check("reordered rows are DIFFERENT (order is never ignored)", mutate(lambda f: edit_text(f, lambda t: "\n".join([t.split("\n")[0], t.split("\n")[2], t.split("\n")[1]] + t.split("\n")[3:]))) == DIFFERENT)
check("changed header is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t.replace(t.split("\n")[0].split(",")[0], "renamed_col", 1))) == DIFFERENT)
check("missing value replaced by 0 is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t.replace(",,", ",0,", 1))) == DIFFERENT)
check("UTF-8 BOM added is DIFFERENT", mutate(lambda f: f.write_bytes(b"\xef\xbb\xbf" + f.read_bytes())) == DIFFERENT)
check("trailing whitespace added is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t.replace("\n", " \n", 1))) == DIFFERENT)
check("lone CR character is DIFFERENT", mutate(lambda f: edit_text(f, lambda t: t.replace("\n", "\r", 1))) == DIFFERENT)

# 4. missing / extra files
d, reg = fresh(); (reg / TARGET).unlink(); (reg / "surprise.csv").write_text("a\n1\n")
a = compare_phase3_outputs(APPROVED, reg).set_index("file").status
check("missing file is reported MISSING and extra file EXTRA, neither accepted", a[TARGET] == MISSING and a["surprise.csv"] == EXTRA and MISSING not in ACCEPTED_REPRO and EXTRA not in ACCEPTED_REPRO)
shutil.rmtree(d, ignore_errors=True)

# 5. the approved files themselves were never changed by this test
check("approved files untouched by the comparison", before == {p.name: p.read_bytes() for p in APPROVED.iterdir() if p.is_file()})

print(f"\n{sum(checks)}/{len(checks)} self-checks passed")
sys.exit(0 if all(checks) else 1)
