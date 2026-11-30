"""EduRescue - Phase 2 setup check.

Run:  python check_setup.py
It only CHECKS your setup. It does not analyse any data.
"""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
ok = True


def report(passed, message):
    global ok
    print(("[OK]   " if passed else "[FAIL] ") + message)
    if not passed:
        ok = False


print("EduRescue - setup check\n")
print(f"Python version: {sys.version.split()[0]}")
report(sys.version_info >= (3, 10), "Python 3.10 or newer")
report(sys.prefix != sys.base_prefix, "Virtual environment (.venv) is active")

print()
for pkg in ["streamlit", "pandas", "numpy", "plotly", "pulp"]:
    try:
        module = importlib.import_module(pkg)
        report(True, f"{pkg} {getattr(module, '__version__', '')}".strip())
    except ImportError:
        report(False, f"{pkg} is NOT installed (run: pip install -r requirements.txt)")

print()
raw = ROOT / "data" / "raw"
expected = [
    "basic_edu_share.csv",
    "learning_adjusted_years.csv",
    "out_of_school_children.csv",
    "gender_edu_gap.csv",
    "children-not-in-school.csv",
    "custom_geo.json",
]
for name in expected:
    report((raw / name).is_file(), f"data/raw/{name} found")

geo_file = raw / "custom_geo.json"
if geo_file.is_file():
    try:
        with open(geo_file, encoding="utf-8") as f:
            n = len(json.load(f)["features"])
        report(n == 54, f"custom_geo.json has {n} features (expected 54)")
    except Exception as exc:
        report(False, f"custom_geo.json could not be read: {exc}")

print()
for folder in ["data/processed", "notebooks", "src", "pages", "reports"]:
    report((ROOT / folder).is_dir(), f"folder {folder}/ exists")

print("\n" + ("SETUP COMPLETE - everything passed." if ok else "SETUP INCOMPLETE - fix the [FAIL] lines above."))
sys.exit(0 if ok else 1)
