"""EduRescue - Phase 4: integrity checks, Phase 3 re-validation and map tests."""
import hashlib
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from src.data_processing import INDICATORS, OUT as P3, RAW, ROOT, sha256_dir
from src.phase4_integrity import compare_to_baseline, sha256_file
from src.validation import CONFIRMATIONS, run_validation


PASSED, FAILED, SKIPPED, BLOCKED = "PASSED", "FAILED", "SKIPPED", "BLOCKED"
STATUSES = (PASSED, FAILED, SKIPPED, BLOCKED)


class Results:
    """Honest test log. Every test has exactly one status:
    PASSED  - the test was executed and its condition held
    FAILED  - the test was executed and its condition did not hold
    SKIPPED - the test was deliberately not executed (for example --no-browser)
    BLOCKED - the test could not be executed (for example Playwright/Chromium or shapely is not installed)
    SKIPPED and BLOCKED tests are NEVER counted as passed."""

    def __init__(self):
        self.rows = []

    def _append(self, test_id, category, check, status, detail):
        assert status in STATUSES, status
        self.rows.append(dict(test_id=test_id, category=category, check=check, status=status, detail=str(detail)))

    def add(self, test_id, category, check, passed, detail=""):
        """An executed test: passed is a real True/False result."""
        self._append(test_id, category, check, PASSED if bool(passed) else FAILED, detail)

    def skip(self, test_id, category, check, reason):
        self._append(test_id, category, check, SKIPPED, reason)

    def block(self, test_id, category, check, reason):
        self._append(test_id, category, check, BLOCKED, reason)

    def counts(self):
        d = pd.DataFrame(self.rows)
        c = {s: int((d.status == s).sum()) if len(d) else 0 for s in STATUSES}
        c["total"] = len(d)
        return c

    def df(self):
        d = pd.DataFrame(self.rows)
        d["passed"] = d.status == PASSED      # kept for older readers of the CSV; True ONLY for executed-and-passed tests
        return d


def summary_line(c):
    return f"{c[PASSED]} passed, {c[FAILED]} failed, {c[SKIPPED]} skipped, {c[BLOCKED]} blocked (of {c['total']} tests)"


# ---------------------------------------------------------------- Phase 3 re-validation on the shipped files
def rerun_phase3_checks():
    """Run the unchanged Phase 3 validation (src/validation.py) against the Phase 3 files exactly as they sit on disk.
    Nothing is written to data/processed/."""
    rd = lambda n, **k: pd.read_csv(P3 / n, **k)
    long = rd("observations_long.csv")
    long["review_flag"] = long["review_flag"].fillna("")
    zr = rd("dq_zero_review.csv")
    zr["review_flag"] = zr["review_flag"].fillna("")
    cs = rd("raw_checksums.csv")
    r = dict(master=rd("africa_master_countries.csv"), registry=rd("indicator_registry.csv"), long=long,
             latest=rd("latest_observations_long.csv"), wide=rd("latest_observations_wide.csv"),
             unmapped=rd("unmapped_african_observations.csv"), missing_accounting=rd("dq_missing_accounting.csv"),
             excluded=rd("dq_excluded_entities.csv"), load_stats=rd("dq_file_summary.csv"), gender_pairs=rd("gender_same_year_pairs.csv"),
             zero_review=zr, hash_before=dict(zip(cs.file, cs.sha256)), hash_after=sha256_dir(RAW))
    return run_validation(r)


IDENTICAL = "IDENTICAL"
LINE_ENDINGS_ONLY = "EQUIVALENT - line endings only"
DIFFERENT = "DIFFERENT"
MISSING = "MISSING (not regenerated)"
EXTRA = "EXTRA (not in approved outputs)"
ACCEPTED_REPRO = (IDENTICAL, LINE_ENDINGS_ONLY)


def _norm_crlf(b):
    """The ONLY normalisation allowed: Windows line ending CRLF -> LF, done in memory. Lone CR characters are left alone."""
    return b.replace(b"\r\n", b"\n")


def _line_endings(b):
    crlf = b.count(b"\r\n")
    return f"CRLF={crlf}; LF-only={b.count(chr(10).encode()) - crlf}; lone-CR={b.count(chr(13).encode()) - crlf}"


def compare_phase3_outputs(approved_dir, regenerated_dir):
    """Compare every approved Phase 3 output file with its regenerated twin. Nothing is written to either folder.

    Method (strictest first):
      1. identical SHA-256                                   -> IDENTICAL
      2. identical SHA-256 after converting CRLF to LF in
         memory (nothing else is changed)                    -> EQUIVALENT - line endings only
      3. anything else (a changed value, header, row, row order, encoding/BOM, extra or missing file) -> DIFFERENT
    Row order is NEVER ignored and duplicate rows are never collapsed: all Phase 3 outputs are deterministic, sorted files.
    For CSV files the cell-level figures below are an extra audit (every cell read as text, nothing converted, empty cells kept empty)."""
    approved_dir, regenerated_dir = Path(approved_dir), Path(regenerated_dir)
    names = {f.name for f in approved_dir.iterdir() if f.is_file() and f.name != ".gitkeep"}
    regen = {f.name for f in regenerated_dir.iterdir() if f.is_file() and f.name != ".gitkeep"} if regenerated_dir.is_dir() else set()
    rows = []
    for name in sorted(names | regen):
        r = dict(file=name, status="", strict_sha256_equal="", sha256_equal_after_crlf_to_lf="", approved_line_endings="", regenerated_line_endings="",
                 approved_bom="", regenerated_bom="", utf8_decodable="", rows_approved="", rows_regenerated="", columns_equal="",
                 empty_cells_approved="", empty_cells_regenerated="", cells_different="", first_difference="")
        if name not in regen:
            r["status"] = MISSING; rows.append(r); continue
        if name not in names:
            r["status"] = EXTRA; rows.append(r); continue
        a, b = (approved_dir / name).read_bytes(), (regenerated_dir / name).read_bytes()
        r["strict_sha256_equal"] = hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()
        an, bn = _norm_crlf(a), _norm_crlf(b)
        r["sha256_equal_after_crlf_to_lf"] = hashlib.sha256(an).hexdigest() == hashlib.sha256(bn).hexdigest()
        r["approved_line_endings"], r["regenerated_line_endings"] = _line_endings(a), _line_endings(b)
        r["approved_bom"], r["regenerated_bom"] = a.startswith(b"\xef\xbb\xbf"), b.startswith(b"\xef\xbb\xbf")
        try:
            at, bt = an.decode("utf-8"), bn.decode("utf-8"); r["utf8_decodable"] = True
        except UnicodeDecodeError:
            at = bt = None; r["utf8_decodable"] = False
        if name.lower().endswith(".csv") and at is not None:
            try:
                da = pd.read_csv(io.StringIO(at), dtype=str, keep_default_na=False)
                db = pd.read_csv(io.StringIO(bt), dtype=str, keep_default_na=False)
                r["rows_approved"], r["rows_regenerated"] = len(da), len(db)
                r["columns_equal"] = list(da.columns) == list(db.columns)
                r["empty_cells_approved"], r["empty_cells_regenerated"] = int((da == "").sum().sum()), int((db == "").sum().sum())
                r["cells_different"] = int((da.values != db.values).sum()) if da.shape == db.shape and r["columns_equal"] else "n/a (shape or columns differ)"
            except Exception as exc:
                r["first_difference"] = f"could not parse as CSV: {exc}"
        if r["strict_sha256_equal"]:
            r["status"] = IDENTICAL
        elif r["sha256_equal_after_crlf_to_lf"]:
            r["status"] = LINE_ENDINGS_ONLY
        else:
            r["status"] = DIFFERENT
            al, bl = an.splitlines(), bn.splitlines()
            for n in range(max(len(al), len(bl))):
                x, y = (al[n] if n < len(al) else b"<no line>"), (bl[n] if n < len(bl) else b"<no line>")
                if x != y:
                    r["first_difference"] = f"line {n + 1}: approved={x[:120]!r} regenerated={y[:120]!r}"
                    break
        rows.append(r)
    return pd.DataFrame(rows)


def reproduce_phase3_in_temp_copy():
    """Re-run the real Phase 3 pipeline (run_pipeline.py) in a temporary COPY and compare every output with the approved files
    (compare_phase3_outputs). The real data/processed/ folder is not touched."""
    tmp = Path(tempfile.mkdtemp(prefix="edurescue_repro_"))
    try:
        shutil.copytree(ROOT / "src", tmp / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "data" / "raw", tmp / "data" / "raw")
        (tmp / "data" / "processed").mkdir(parents=True)
        shutil.copy(ROOT / "run_pipeline.py", tmp / "run_pipeline.py")
        proc = subprocess.run([sys.executable, "run_pipeline.py"], cwd=tmp, capture_output=True, text=True)
        passed_line = [l for l in proc.stdout.splitlines() if "checks passed" in l]
        audit = compare_phase3_outputs(ROOT / "data" / "processed", tmp / "data" / "processed")
        diffs = [f"{r.file}: {r.status}" for r in audit.itertuples() if r.status not in ACCEPTED_REPRO]
        return dict(exit_code=proc.returncode, summary=passed_line[0].strip() if passed_line else proc.stdout[-200:],
                    differing_files=diffs, audit=audit)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- independent expected values from the RAW csv files
def raw_expected(indicator_id, mode, year=None):
    """{iso3: (value, year)} computed straight from data/raw/*.csv, independent of every Phase 3 output."""
    if indicator_id == "oos_children_total":
        m, f = raw_expected("oos_children_male", "series"), raw_expected("oos_children_female", "series")
        series = {}
        for code in set(m) & set(f):
            md, fd = dict(m[code]), dict(f[code])
            series[code] = [(y, md[y] + fd[y]) for y in sorted(set(md) & set(fd))]
    else:
        series = raw_expected_series(indicator_id)
    if mode == "series":
        return series
    out = {}
    for code, s in series.items():
        if mode == "exact":
            hit = [v for y, v in s if y == year]
            if hit:
                out[code] = (hit[0], year)
        elif s:
            out[code] = (s[-1][1], s[-1][0])
    return out


_RAW_CACHE = {}


def raw_expected_series(indicator_id):
    ind = next(i for i in INDICATORS if i["indicator_id"] == indicator_id)
    key = ind["source_file"]
    if key not in _RAW_CACHE:
        _RAW_CACHE[key] = pd.read_csv(RAW / key)
    d = _RAW_CACHE[key]
    d = d[d[ind["source_column"]].notna() & d.Code.notna()]
    return {c: sorted(zip(g.Year.astype(int), g[ind["source_column"]].astype(float))) for c, g in d.groupby("Code")}


def hex_to_rgb(h):
    h = h.lstrip("#")
    return "rgb(%d, %d, %d)" % tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def figure_tests(res, spec, fig, tab, meta, geo_ids, title):
    """Tests on the real figure object, checked against values read straight from the raw CSVs."""
    t = f"{spec.map_id} {spec.indicator_id} {spec.year or 'latest'}"
    chor = [d for d in fig.data if d.type == "choropleth"]
    locs = [l for d in chor for l in d.locations]
    res.add(f"{spec.map_id}-F1", "map-figure", f"{t}: every GeoJSON feature is drawn exactly once (54 features, no extras, no MUS/SYC)",
            sorted(locs) == sorted(geo_ids) and not ({"MUS", "SYC"} & set(locs)), f"{len(locs)} locations")
    exp = raw_expected(spec.indicator_id, "exact" if spec.mode == "exact_year" else "latest", spec.year)
    exp = {k: v for k, v in exp.items() if k in set(geo_ids)}
    got = {r.iso3: (r.value, r.observation_year) for r in tab.itertuples() if r.status != "missing"}
    same = set(exp) == set(got) and all(abs(exp[k][0] - got[k][0]) < 1e-9 and exp[k][1] == got[k][1] for k in exp)
    res.add(f"{spec.map_id}-F2", "map-data", f"{t}: values and years on the map equal the ORIGINAL raw csv values (independent re-read)",
            same, f"{len(got)} countries with data; {len(set(exp) ^ set(got))} mismatching country codes")
    zero_raw = {k for k, v in exp.items() if v[0] == 0}
    zero_map = set(tab[tab.status == "zero"].iso3)
    res.add(f"{spec.map_id}-F3", "map-zero-vs-missing", f"{t}: zero-coloured features are exactly the genuine raw zeros; missing are never zero",
            zero_raw == zero_map and set(tab[tab.status == "missing"].iso3).isdisjoint(set(exp)),
            f"{len(zero_map)} genuine zeros; {meta['n_missing']} missing")
    if spec.mode == "exact_year":
        res.add(f"{spec.map_id}-F4", "map-year", f"{t}: exact-year map uses only year {spec.year}",
                set(tab.observation_year.dropna().astype(int)) <= {spec.year} and "EXACT YEAR" in title, str(meta["observation_years"]))
    else:
        lab = [d for d in fig.data if d.type == "scattergeo" and d.mode == "text"]
        shown = sorted(int(x) for d in lab for x in d.text)
        want = sorted(int(y) for y in tab.observation_year.dropna())
        res.add(f"{spec.map_id}-F4", "map-year", f"{t}: every observed country shows its own actual year; title says years differ",
                shown == want and "years DIFFER" in title, f"{len(shown)} year labels")
    unv = spec.indicator_id == "pre_primary_age_UNVERIFIED"
    res.add(f"{spec.map_id}-F5", "map-unverified", f"{t}: UNVERIFIED label present exactly when the indicator is the unverified one",
            ("UNVERIFIED" in title) == unv)


def browser_tests(res, spec, fig, rr, png_ok):
    t = f"{spec.map_id} {spec.indicator_id} {spec.year or 'latest'}"
    chor = [d for d in fig.data if d.type == "choropleth"]
    dom = rr.get("traces", [])
    res.add(f"{spec.map_id}-R1", "browser-render", f"{t}: map opened in a real browser and polygons were drawn", rr["rendered"] and not rr["errors"],
            rr["errors"] or f"{rr.get('total_paths', 0)} polygons drawn")
    if not rr["rendered"]:
        return
    res.add(f"{spec.map_id}-R2", "browser-render", f"{t}: drawn polygons per colour group equal the data (54 in total)",
            sorted(x["n"] for x in dom) == sorted(len(d.locations) for d in chor) and rr["total_paths"] == 54,
            f"drawn {sorted(x['n'] for x in dom)} vs expected {sorted(len(d.locations) for d in chor)}")
    colour_ok = True
    for d in chor:
        if d.name in ("missing", "zero"):
            want = hex_to_rgb(d.colorscale[0][1])
            colour_ok &= any(x["n"] == len(d.locations) and x["fills"] == [want] for x in dom)
    res.add(f"{spec.map_id}-R3", "browser-render", f"{t}: missing polygons are drawn grey and genuine zeros magenta (distinct)", colour_ok)
    res.add(f"{spec.map_id}-R4", "browser-render", f"{t}: no polygon is abnormally large (would indicate inverted geometry)",
            max(x["maxFrac"] for x in dom) < 0.35 * rr["svgArea"], f"largest polygon uses {max(x['maxFrac'] for x in dom) / rr['svgArea']:.1%} of the map area")
    if spec.mode == "latest":
        lab = [d for d in fig.data if d.type == "scattergeo" and d.mode == "text"]
        want = sorted(x for d in lab for x in d.text)
        res.add(f"{spec.map_id}-R5", "browser-render", f"{t}: year labels visible in the rendered page equal the data years",
                sorted(rr["labels"]) == want, f"{len(rr['labels'])} labels")
    res.add(f"{spec.map_id}-R6", "browser-render", f"{t}: screenshot saved and is not blank", png_ok[0], f"{png_ok[1]:.0%} of pixels non-white")


def browser_tests_not_run(res, spec, status, reason):
    """Record every browser test of this map as SKIPPED or BLOCKED (never as passed)."""
    t = f"{spec.map_id} {spec.indicator_id} {spec.year or 'latest'}"
    items = [("R1", f"{t}: map opened in a real browser and polygons were drawn"),
             ("R2", f"{t}: drawn polygons per colour group equal the data (54 in total)"),
             ("R3", f"{t}: missing polygons are drawn grey and genuine zeros magenta (distinct)"),
             ("R4", f"{t}: no polygon is abnormally large (would indicate inverted geometry)")]
    if spec.mode == "latest":
        items.append(("R5", f"{t}: year labels visible in the rendered page equal the data years"))
    items.append(("R6", f"{t}: screenshot saved and is not blank"))
    for code, text in items:
        (res.block if status == BLOCKED else res.skip)(f"{spec.map_id}-{code}", "browser-render", text, reason)


def package_tests(res, maps_dir, specs, screenshots_regenerated):
    """Delivery-completeness tests: every map in the index must exist as a real interactive HTML file."""
    import re
    maps_dir = Path(maps_dir)
    stems = [s.file_stem for s in specs]
    missing_html = [s for s in stems if not (maps_dir / f"{s}.html").is_file()]
    tiny = [s for s in stems if (maps_dir / f"{s}.html").is_file() and (maps_dir / f"{s}.html").stat().st_size < 100_000]
    no_plot = [s for s in stems if (maps_dir / f"{s}.html").is_file() and "Plotly" not in (maps_dir / f"{s}.html").read_text(encoding="utf-8", errors="ignore")[:5_000_000]]
    res.add("PKG-1", "package", f"All {len(stems)} interactive HTML map files exist", not missing_html,
            f"{len(stems) - len(missing_html)}/{len(stems)} present" + (f"; MISSING: {', '.join(missing_html)}" if missing_html else ""))
    res.add("PKG-2", "package", "Every map HTML is a real Plotly page (not empty or a placeholder)", not tiny and not no_plot,
            f"too small: {tiny or 'none'}; no Plotly content: {no_plot or 'none'}")
    res.add("PKG-3", "package", "Local plotly.min.js is present next to the maps (maps open without downloading Plotly)",
            (maps_dir / "plotly.min.js").is_file() and (maps_dir / "plotly.min.js").stat().st_size > 1_000_000)
    idx = maps_dir / "index.html"
    html_text = idx.read_text(encoding="utf-8") if idx.is_file() else ""
    targets = re.findall(r"""(?:href|src)=['"]([^'"#]+)['"]""", html_text)
    bad = [t for t in targets if not (maps_dir / t).is_file()]
    linked_html = {t for t in targets if t.endswith(".html")}
    res.add("PKG-4", "package", f"index.html: every link and image points to an existing file; all {len(stems)} maps are linked",
            idx.is_file() and not bad and linked_html == {f"{s}.html" for s in stems},
            f"{len(targets) - len(bad)}/{len(targets)} targets exist; {len(linked_html)} map links" + (f"; BROKEN: {bad}" if bad else ""))
    pngs_missing = [s for s in stems if not (maps_dir / f"{s}.png").is_file()]
    if screenshots_regenerated:
        res.add("PKG-5", "package", f"A PNG screenshot exists for each of the {len(stems)} maps (created in this run)", not pngs_missing,
                f"{len(stems) - len(pngs_missing)}/{len(stems)}")
    else:
        res.skip("PKG-5", "package", f"A PNG screenshot exists for each of the {len(stems)} maps (created in this run)",
                 f"screenshots were not regenerated in this run (browser not run); {len(stems) - len(pngs_missing)}/{len(stems)} PNG files exist on disk from an earlier run")
