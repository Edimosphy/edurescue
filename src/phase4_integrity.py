"""EduRescue - Phase 4: file-integrity helpers (SHA-256 snapshots and comparisons).

Used to prove that Phase 4 never changes any file that existed before Phase 4 started.
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE4_DATA = ROOT / "data" / "phase4"
BASELINE_FILE = PHASE4_DATA / "phase3_baseline_checksums.csv"
APPROVED_UPDATES_FILE = PHASE4_DATA / "approved_documentation_updates.csv"   # documentation files the user asked to be updated
OK_STATUSES = ("UNCHANGED", "UPDATED (approved)")

# Folders / names that are created by Phase 4 or by Python itself and are therefore not part of the baseline.
_SKIP_DIRS = {"__pycache__", ".venv", "venv", ".git", ".ipynb_checkpoints"}
_PHASE4_PREFIXES = ("data/phase4/", "reports/phase4/")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def role_of(rel):
    """Plain-language role of a file inside the project."""
    if rel.startswith("data/raw/"):
        return "raw dataset"
    if rel.startswith("data/processed/"):
        return "Phase 3 processed output"
    if rel.startswith("src/"):
        return "source code (Phase 2/3)"
    return "project file"


def snapshot(root=ROOT, include_phase4=False):
    """SHA-256 of every project file (excluding Python caches and, by default, Phase 4 outputs)."""
    rows = []
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or any(part in _SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        rel = p.relative_to(root).as_posix()
        if not include_phase4 and (rel.startswith(_PHASE4_PREFIXES) or rel.startswith("src/phase4_")
                                   or rel in PHASE4_NEW_FILES):
            continue
        rows.append(dict(relative_path=rel, role=role_of(rel), sha256=sha256_file(p), size_bytes=p.stat().st_size))
    return pd.DataFrame(rows)


# Files that Phase 4 adds at the project top level (so they are not mistaken for pre-existing files).
PHASE4_NEW_FILES = {"run_phase4.py", "requirements-phase4.txt", "PHASE4_README.md", "PHASE4_WINDOWS_POWERSHELL_GUIDE.md"}


def compare_to_baseline(root=ROOT, baseline_file=BASELINE_FILE):
    """Compare the current files with the frozen baseline. Returns a table with one row per baseline file."""
    base = pd.read_csv(baseline_file)
    now = snapshot(root)
    m = base.merge(now[["relative_path", "sha256"]], on="relative_path", how="left", suffixes=("_baseline", "_now"))
    approved = {}
    if Path(APPROVED_UPDATES_FILE).is_file():
        a = pd.read_csv(APPROVED_UPDATES_FILE)
        approved = dict(zip(a.relative_path, a.new_sha256))

    def status(r):
        if pd.isna(r.sha256_now):
            return "MISSING NOW"
        if r.sha256_baseline == r.sha256_now:
            return "UNCHANGED"
        # a change is accepted ONLY for an explicitly approved documentation file whose new hash is the recorded one
        return "UPDATED (approved)" if approved.get(r.relative_path) == r.sha256_now else "CHANGED"
    m["status"] = m.apply(status, axis=1)
    return m


if __name__ == "__main__":  # create the baseline (done once, before Phase 4 code was written)
    PHASE4_DATA.mkdir(parents=True, exist_ok=True)
    snap = snapshot()
    snap.to_csv(BASELINE_FILE, index=False)
    print(f"Baseline of {len(snap)} files written to {BASELINE_FILE}")
