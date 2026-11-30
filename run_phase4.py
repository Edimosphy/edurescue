"""EduRescue - Phase 4 runner: GeoJSON validation, code matching, audits, real choropleth maps and tests.

Usage (from the project folder, with the virtual environment active):
    python run_phase4.py                 full run (includes the real-browser rendering test if Playwright is installed)
    python run_phase4.py --no-browser    skip the browser rendering test (its tests are reported as SKIPPED, never as passed)
    python run_phase4.py --skip-reproduce  skip re-running Phase 3 in a temporary copy

Phase 3 files are only READ. All Phase 4 results go to data/phase4/ and reports/phase4/.
"""
import argparse
import html
import importlib.util
import sys

# Friendly pre-flight check: say clearly what is missing instead of showing a long Python error.
_missing = [m for m in ("pandas", "plotly") if importlib.util.find_spec(m) is None]
if _missing:
    print("STOP: these required Python packages are not installed:", ", ".join(_missing))
    print("Fix (PowerShell, inside the project folder, with the virtual environment active):")
    print("    pip install -r requirements-phase4.txt")
    sys.exit(3)

import pandas as pd

from src import geo_validation as gv
from src import phase4_audit as au
from src import phase4_maps as pm
from src import phase4_render as pr
from src.phase4_checks import (BLOCKED, SKIPPED, Results, browser_tests, browser_tests_not_run, figure_tests, package_tests,
                               rerun_phase3_checks, reproduce_phase3_in_temp_copy, summary_line, ACCEPTED_REPRO, LINE_ENDINGS_ONLY, IDENTICAL)
from src.phase4_integrity import BASELINE_FILE, OK_STATUSES, PHASE4_DATA, ROOT, compare_to_baseline
from src.phase4_report import write_report

REPORTS = ROOT / "reports" / "phase4"
MAPS = REPORTS / "maps"


def save(df, name):
    df.to_csv(PHASE4_DATA / name, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--skip-reproduce", action="store_true")
    a = ap.parse_args()
    PHASE4_DATA.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    R = Results()

    # ---------------------------------------------------------------- 0. integrity BEFORE
    before = compare_to_baseline()
    R.add("INT-1", "phase3-integrity", "BEFORE Phase 4 run: every pre-Phase-4 file equals its frozen SHA-256 (only the approved README update may differ)",
          before.status.isin(OK_STATUSES).all(), f"{int((before.status == 'UNCHANGED').sum())} unchanged, {int((before.status == 'UPDATED (approved)').sum())} approved doc update, of {len(before)}")
    print(f"[1/9] Integrity before: {int((before.status == 'UNCHANGED').sum())}/{len(before)} files unchanged")

    # ---------------------------------------------------------------- 1. Phase 3 re-validation
    p3v = rerun_phase3_checks()
    save(p3v, "phase4_phase3_validation_rerun.csv")
    for i, r in enumerate(p3v.itertuples(), 1):
        R.add(f"P3-{i:02d}", "phase3-rerun", f"[{r.confirms}] {r.check}", r.passed, r.detail)
    print(f"[2/9] Phase 3 checks rerun on shipped files: {int(p3v.passed.sum())}/{len(p3v)} passed")
    repro = None
    if a.skip_reproduce:
        R.skip("P3-REPRO", "phase3-rerun", "Re-running the real Phase 3 pipeline in a temporary copy gives 27/27 checks and equivalent outputs", "skipped on request (--skip-reproduce)")
    else:
        repro = reproduce_phase3_in_temp_copy()
        audit = repro["audit"]
        save(audit, "phase3_reproduction_audit.csv")
        n_id = int((audit.status == IDENTICAL).sum()); n_le = int((audit.status == LINE_ENDINGS_ONLY).sum()); n_bad = int((~audit.status.isin(ACCEPTED_REPRO)).sum())
        R.add("P3-REPRO", "phase3-rerun",
              "Re-running the real Phase 3 pipeline in a temporary copy gives 27/27 checks and equivalent outputs (byte-identical, or identical after converting CRLF to LF only)",
              repro["exit_code"] == 0 and n_bad == 0 and "27/27" in repro["summary"],
              f"{repro['summary']}; {len(audit)} files compared: {n_id} byte-identical, {n_le} equivalent apart from line endings, {n_bad} different/missing/extra"
              + (f" -> {repro['differing_files']}" if n_bad else "") + "; details: data/phase4/phase3_reproduction_audit.csv")
        print(f"      reproduction: {repro['summary']} | {n_id} byte-identical, {n_le} line-endings-only, {n_bad} real differences")

    # ---------------------------------------------------------------- 2. GeoJSON validation
    gj = gv.load_geojson()
    p3 = au.load_phase3()
    geo_ids = [f["properties"]["iso_a3"] for f in gj["features"]]
    fa = gv.audit_features(gj, p3["africa_master_countries"].iso3)
    fa["all_hard_checks_pass"] = gv.feature_pass(fa)
    save(fa, "phase4_geojson_feature_audit.csv")
    tv, to, tg, topo_status = gv.topology_audit(gj)
    for n, d in (("validity", tv), ("overlaps", to), ("gaps", tg)):
        if len(d) or n == "overlaps" and gv.HAVE_SHAPELY:
            save(d, f"phase4_geojson_topology_{n}.csv")
    save(pd.DataFrame([dict(status=topo_status)]), "phase4_geojson_topology_status.csv")
    R.add("GEO-1", "geojson", "GeoJSON is a FeatureCollection with exactly 54 features", gj.get("type") == "FeatureCollection" and len(fa) == 54, f"{len(fa)} features")
    R.add("GEO-2", "geojson", "All 54 features pass every hard check (Feature object, properties, geometry, iso_a3 format/unique/not placeholder, allowed type, numeric finite coordinates, lon/lat ranges, closed rings, >=4 positions, non-zero area, in Phase 3 master)",
          fa.all_hard_checks_pass.all(), f"{int(fa.all_hard_checks_pass.sum())}/54")
    R.add("GEO-3", "geojson", "properties.iso_a3: 54 unique, 3 uppercase letters, none is the placeholder -99", fa.iso_a3_unique.all() and fa.iso_a3_format_ok.all() and fa.iso_a3_not_placeholder.all())
    R.add("GEO-4", "geojson", "Geometry types are only Polygon (31) and MultiPolygon (23)", set(fa.geometry_type) <= gv.ALLOWED_GEOMETRY_TYPES, str(fa.geometry_type.value_counts().to_dict()))
    R.add("GEO-5", "geojson", "All coordinates are finite numbers inside longitude -180..180 and latitude -90..90",
          (fa.nonfinite_positions + fa.nonnumeric_positions + fa.bad_position_length + fa.lon_out_of_range + fa.lat_out_of_range).sum() == 0, f"{int(fa.n_positions.sum()):,} positions checked")
    R.add("GEO-6", "geojson", "Every polygon ring is closed (first = last position) and has at least 4 positions", (fa.rings_not_closed + fa.rings_too_short).sum() == 0, f"{int(fa.n_rings.sum())} rings")
    R.add("GEO-7", "geojson", "No feature spans more than 180 degrees of longitude in a single ring (no antimeridian problem)", (fa.max_ring_lon_span < 180).all())
    R.add("GEO-8", "geojson", "All features lie inside a generous Africa sanity box", (~fa.outside_africa_sanity_box).all())
    if not gv.HAVE_SHAPELY:
        why = "shapely is not installed (pip install shapely): topology was NOT verified"
        R.block("GEO-9", "geojson-topology", "Topology library (shapely) available and topology audit executed", why)
        R.block("GEO-10", "geojson-topology", "Every feature geometry is topologically valid (shapely)", why)
        R.block("GEO-11", "geojson-topology", "No two features overlap (area above 1e-6 square degrees)", why)
    else:
        R.add("GEO-9", "geojson-topology", f"Topology library status: {topo_status}", True)
        R.add("GEO-10", "geojson-topology", "Every feature geometry is topologically valid (shapely)", bool(tv.is_valid.all()), f"{int(tv.is_valid.sum())}/54 valid")
        R.add("GEO-11", "geojson-topology", "No two features overlap (area above 1e-6 square degrees)", len(to) == 0, f"{len(to)} overlapping pairs")
    R.add("GEO-12", "geojson", "Phase 3 master list and GeoJSON hold the same 54 ISO3 codes", set(geo_ids) == set(p3["africa_master_countries"].iso3))
    print(f"[3/9] GeoJSON: {int(fa.all_hard_checks_pass.sum())}/54 features pass; topology: {topo_status}; gaps: {len(tg)}; overlaps: {len(to)}")

    # ---------------------------------------------------------------- 3. matching and audits
    cm = au.code_matching_audit(gj, p3); save(cm, "phase4_code_matching_audit.csv")
    save(au.feature_join_audit(gj, p3), "phase4_feature_join_audit.csv")
    rc = au.raw_code_audit(gj); save(rc, "phase4_raw_unmatched_codes_audit.csv")
    rec = au.observation_reconciliation(gj, p3); save(rec, "phase4_observation_reconciliation.csv")
    hc = au.headline_counts(gj, p3)
    terr = au.african_territory_finding(gj, p3); save(terr, "phase4_african_territories_excluded_in_phase3.csv")
    ua = au.unmapped_audit(gj, p3); save(ua, "phase4_unmapped_observations_audit.csv")
    us = au.unmapped_summary(gj, p3); save(us, "phase4_unmapped_summary.csv")
    cov_long = au.country_indicator_coverage(gj, p3); save(cov_long, "phase4_country_indicator_coverage.csv")
    cov = au.country_coverage_summary(gj, p3, cov_long); save(cov, "phase4_country_coverage_audit.csv")
    save(au.indicator_map_coverage(gj, p3), "phase4_indicator_map_coverage.csv")
    save(au.exact_year_availability(gj, p3), "phase4_exact_year_availability.csv")
    names = au.name_classification_audit(gj, p3); save(names, "phase4_country_name_classification_audit.csv")

    R.add("MAT-1", "code-matching", "Every ISO3 in every Phase 3 table (except the unmapped file) is a GeoJSON feature", cm[~cm.phase3_file.str.startswith("unmapped")].as_expected.all())
    R.add("MAT-2", "code-matching", "The only codes outside the GeoJSON in the unmapped file are MUS and SYC", bool(cm[cm.phase3_file.str.startswith("unmapped")].as_expected.all()))
    R.add("MAT-3", "code-matching", "No ISO3 code in any Phase 3 table is blank, lower-case or padded", int(cm.rows_with_blank_iso3.sum() + cm.iso3_not_uppercase_or_padded.sum()) == 0)
    R.add("MAT-4", "code-matching", "Original csv files re-read independently: non-blank counts equal Phase 3 per indicator (11,011 mapped; 497 MUS/SYC)", bool(rec.matches.all()), f"{rec.iloc[-1].raw_nonblank_for_geojson_countries} / {rec.iloc[-1].raw_nonblank_for_MUS_SYC}")
    R.add("MAT-5", "code-matching", "Headline counts equal the approved figures (11,011 supplied mapped; 348 derived; 497 MUS/SYC; 11,508 African non-blank)",
          (hc["supplied_mapped"], hc["derived"], hc["unmapped_mus_syc"], hc["total_nonblank_african"]) == (11011, 348, 497, 11508), str(hc))
    R.add("MAT-6", "code-matching", "52 of 54 features carry observations; ESH and MYT carry none in any Phase 3 table",
          set(p3["observations_long"].iso3) == set(geo_ids) - {"ESH", "MYT"}, f"{p3['observations_long'].iso3.nunique()} countries with data")
    R.add("AUD-1", "unmapped", "MUS and SYC have no polygon and are absent from every main Phase 3 table", not ({"MUS", "SYC"} & (set(geo_ids) | set(p3["observations_long"].iso3))))
    R.add("AUD-2", "unmapped", "MUS (360) and SYC (137) observations are all present in the unmapped file", us.set_index("iso3").observations.to_dict() == {"MUS": 360, "SYC": 137}, str(us.set_index("iso3").observations.to_dict()))
    R.add("AUD-3", "classification", "ESH and MYT are non-UN features in both GeoJSON and Phase 3; 52 sovereign states; all 54 continent Africa",
          bool(names.classification_consistent.all()) and int(names.phase3_is_sovereign_state.sum()) == 52 and bool(names.continent_is_Africa.all())
          and set(names[~names.phase3_is_sovereign_state].iso_a3) == {"ESH", "MYT"})
    R.add("AUD-4", "classification", "Map names equal Phase 3 country names for all 54 features", bool(names.name_en_equals_phase3_country.all()))
    R.add("AUD-5", "coverage", "Coverage audit covers 54 features + MUS + SYC (56 countries x 13 indicators)", len(cov) == 56 and len(cov_long) == 56 * 13)
    print(f"[4/9] Audits saved. Headline counts: {hc}")

    # ---------------------------------------------------------------- 4. maps
    long = pd.read_csv(ROOT / "data" / "processed" / "observations_long.csv")
    latest = pd.read_csv(ROOT / "data" / "processed" / "latest_observations_long.csv")
    um = p3["unmapped_african_observations"]
    reg = p3["indicator_registry"]
    master = p3["africa_master_countries"].copy()
    master["map_note"] = master["map_note"].fillna("")
    specs = pm.all_map_specs(reg)
    if a.no_browser:
        use_browser, browser_status, browser_reason = False, SKIPPED, "browser tests skipped on request (--no-browser)"
    else:
        use_browser, browser_reason = pr.browser_available()
        browser_status = BLOCKED
        browser_reason = browser_reason or ""
    index_rows, status_tabs, render_rows = [], [], []
    for spec in specs:
        fig, tab, meta = pm.build_map(spec, gj, long, latest, um, reg, master)
        pm.write_html(fig, MAPS / f"{spec.file_stem}.html")
        title = meta["title"]
        figure_tests(R, spec, fig, tab, meta, geo_ids, title)
        tab.insert(0, "map_id", spec.map_id)
        status_tabs.append(tab.drop(columns=["label_x", "label_y"]).assign(indicator_id=spec.indicator_id, mode=spec.mode, requested_year=spec.year))
        row = dict(map_id=spec.map_id, kind="exact year" if spec.mode == "exact_year" else "latest per country",
                   indicator=spec.indicator_id + (" (UNVERIFIED)" if meta["unverified"] else ""), year=spec.year if spec.year else "varies",
                   coloured=meta["n_value"], genuine_zero=meta["n_zero"], missing=meta["n_missing"],
                   years_shown=("%d" % spec.year) if spec.year else f"{min(meta['observation_years'])}-{max(meta['observation_years'])} ({len(meta['observation_years'])} years)",
                   file=f"{spec.file_stem}.html")
        if use_browser:
            png = MAPS / f"{spec.file_stem}.png"
            rr = pr.render_map(MAPS / f"{spec.file_stem}.html", png, None)
            ok = pr.png_not_blank(png) if rr["rendered"] else (False, 0)
            browser_tests(R, spec, fig, rr, ok)
            render_rows.append(dict(map_id=spec.map_id, polygons_drawn=rr.get("total_paths"), page_errors=rr["errors"], base_layer_stand_in_used=rr["stub_used"],
                                    screenshot=png.name, screenshot_not_blank=ok[0]))
            row["png"] = png.name
        else:
            browser_tests_not_run(R, spec, browser_status, browser_reason)
        index_rows.append(row)
        print(f"      {spec.map_id} {spec.file_stem}: value={meta['n_value']} zero={meta['n_zero']} missing={meta['n_missing']}")
    mi = pd.DataFrame(index_rows)
    save(mi, "phase4_map_index.csv")
    save(pd.concat(status_tabs, ignore_index=True), "phase4_map_feature_status.csv")
    if render_rows:
        save(pd.DataFrame(render_rows), "phase4_render_results.csv")
    print(f"[5/9] {len(specs)} maps built; browser rendering: {'RUN' if use_browser else 'NOT RUN - ' + browser_status}")
    R.add("MAP-1", "maps", "Map set covers all 13 indicators as 'latest' maps plus 8 exact-year maps", len(specs) == 21 and len({s.indicator_id for s in specs if s.mode == 'latest'}) == 13)
    if not use_browser:
        print(f"      BROWSER RENDERING NOT VERIFIED ({browser_status}): {browser_reason}")

    # index.html
    cards = []
    for r in index_rows:
        png_name = r["file"].replace(".html", ".png")
        img = f"<a href='{r['file']}'><img src='{png_name}' alt='{html.escape(str(r['indicator']))}' style='width:100%'></a>" if (MAPS / png_name).is_file() else ""
        cards.append(f"<div class='c'><b>{r['map_id']}</b> - {html.escape(str(r['indicator']))}<br><small>{r['kind']} | years: {r['years_shown']} | coloured {r['coloured']}, zero {r['genuine_zero']}, missing {r['missing']}</small>"
                     f"<br><a href='{r['file']}'>Open interactive map ({r['file']})</a>{img}</div>")
    (MAPS / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>EduRescue Phase 4 maps</title><style>body{font-family:sans-serif;margin:20px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px}.c{border:1px solid #ccc;padding:8px}</style>"
                                     "<h1>EduRescue - Phase 4 maps</h1><p>Click a link or picture to open the interactive map. Latest maps show different years for different countries; the year is printed on each country. Grey = missing (not zero). Magenta = genuine zero.</p><div class='g'>" + "".join(cards) + "</div>", encoding="utf-8")
    package_tests(R, MAPS, specs, screenshots_regenerated=use_browser)

    # ---------------------------------------------------------------- 5. integrity AFTER
    after = compare_to_baseline()
    R.add("INT-2", "phase3-integrity", "AFTER Phase 4 run: every pre-Phase-4 file still equals its frozen SHA-256 (only the approved README update may differ)", after.status.isin(OK_STATUSES).all(),
          f"{int((after.status == 'UNCHANGED').sum())} unchanged, {int((after.status == 'UPDATED (approved)').sum())} approved doc update, of {len(after)}")
    p3_after = after[after.role.isin(["Phase 3 processed output", "raw dataset"])]
    R.add("INT-3", "phase3-integrity", "All raw datasets and all Phase 3 processed outputs unchanged", (p3_after.status == "UNCHANGED").all(), f"{len(p3_after)} files")
    print(f"[6/9] Integrity after: {int((after.status == 'UNCHANGED').sum())}/{len(after)} unchanged")

    # ---------------------------------------------------------------- 6. report
    tests = R.df()
    save(tests, "phase4_test_results.csv")
    save(after.rename(columns={"sha256_baseline": "sha256_before", "sha256_now": "sha256_after"}), "phase4_integrity_after_run.csv")

    def n_(x):
        return int(x)
    suns = cov[cov.in_geojson & cov.feature_type.eq("UN member state")]
    reu = terr.groupby("iso3").nonblank_observations.sum().to_dict()
    ms = um[um.indicator_id.isin(["oos_children_male", "oos_children_female"])].pivot_table(index=["iso3", "year"], columns="indicator_id", values="value").dropna()
    lat_diff = au.indicator_map_coverage(gj, p3)
    findings = [
        f"**F1 - African territories excluded in Phase 3 under a generic reason.** The original files contain observations for Reunion (REU: {reu.get('REU', 0)} observations, gender_edu_gap.csv, 1820-1980) and Saint Helena (SHN: {reu.get('SHN', 0)} observation, children-not-in-school.csv, 1998). "
        "Phase 3 logged them as 'Not an African country in the master list'. They are NOT part of the approved 11,011 / 497 / 11,508 counts and have no polygon. Phase 3 was not changed. **Decision for you:** keep them excluded, or store them separately (like MUS/SYC) in a later approved step. Details: `phase4_african_territories_excluded_in_phase3.csv`.",
        f"**F2 - ESH and MYT carry no data.** Western Sahara and Mayotte are drawn (grey, hover-labelled as non-UN features) but appear in none of the five datasets, so every map shows them as missing. This is expected, not an error.",
        f"**F3 - MUS and SYC cannot be drawn.** {hc['unmapped_mus_syc']} observations (MUS 360, SYC 137) are kept separately and quoted in every map footnote. No boundary was invented.",
        f"**F4 - GeoJSON winding order.** {int(fa.exterior_rings_clockwise.sum())} outer rings are clockwise and {int(fa.hole_rings_counterclockwise.sum())} hole rings are counter-clockwise (the opposite of the RFC 7946 convention). Plotly is expected to draw all 54 features correctly (" + ("verified in this run by the real-browser test R4: no inverted polygons" if use_browser else "NOT verified in this run because the browser tests did not run") + "). The file was not modified. It matters only if the file is later used with a library that enforces RFC 7946.",
        (f"**F5 - Gaps between features.** {len(tg)} enclosed gaps exist between features (largest about {tg.area_deg2.max():.2f} square degrees). By coordinates they are consistent with disputed/unallocated border areas (near 33.7E 21.9N between Egypt and Sudan, near 28.4E 9.7N between Sudan, South Sudan and CAR, and slivers near 35.2E 4.7N where South Sudan, Kenya and Ethiopia meet). Inferred from coordinates, not checked against a boundary authority. They appear white on the maps and are footnoted as 'not missing data'. See `phase4_geojson_topology_gaps.csv`."
         if gv.HAVE_SHAPELY else "**F5 - Topology NOT RUN** (shapely missing)."),
        f"**F6 - Latest maps mix years.** For {int(lat_diff.different_years_across_countries.sum())} of 13 indicators the latest year differs between countries (out-of-school counts range from 1976 to 2019). Every latest map prints each country's year and says so in its title. Do not read them as a single year.",
        f"**F7 - Unverified indicator.** Only the pre-primary map (L12) uses `pre_primary_age_UNVERIFIED`; it carries an UNVERIFIED title, watermark, hover text and footnote.",
        f"**F8 - Derived totals for MUS/SYC.** {len(ms)} MUS/SYC country-years have both male and female out-of-school counts, but Phase 3 stores unmapped countries as raw observations only, so no derived total exists for them. Phase 4 did not add any (preservation rule).",
        "**F9 - Offline base layer.** Plotly's classic geo map normally fetches an invisible base-layer file from cdn.plot.ly (needs internet when you open the map). The polygons themselves always come from the local GeoJSON. If you have no internet, the browser test supplies an empty stand-in for that one file (recorded in phase4_render_results.csv).",
    ]
    geo_md = ("| Check | Result |\n|---|---|\n"
              f"| Features | {len(fa)} (Polygon {int((fa.geometry_type == 'Polygon').sum())}, MultiPolygon {int((fa.geometry_type == 'MultiPolygon').sum())}) |\n"
              f"| Features passing every hard check | {int(fa.all_hard_checks_pass.sum())}/54 |\n"
              f"| Positions checked | {int(fa.n_positions.sum()):,} in {int(fa.n_rings.sum())} rings ({int(fa.n_polygons.sum())} polygons, {int(fa.n_holes.sum())} holes) |\n"
              f"| Non-finite / non-numeric / out-of-range coordinates | {int(fa.nonfinite_positions.sum() + fa.nonnumeric_positions.sum() + fa.lon_out_of_range.sum() + fa.lat_out_of_range.sum())} |\n"
              f"| Unclosed rings / rings with <4 positions / zero-area rings | {int(fa.rings_not_closed.sum())} / {int(fa.rings_too_short.sum())} / {int(fa.rings_zero_area.sum())} |\n"
              f"| Duplicate consecutive positions | {int(fa.duplicate_consecutive_positions.sum())} |\n"
              f"| iso_a3 unique, 3 capital letters, not -99 | {bool(fa.iso_a3_unique.all() and fa.iso_a3_format_ok.all() and fa.iso_a3_not_placeholder.all())} |\n"
              f"| Other code fields that differ from iso_a3 (informational) | {', '.join(fa[fa.other_code_fields_differ_from_iso_a3 != ''].iso_a3)} (e.g. South Sudan adm0_a3=SDS; Phase 3 and all datasets use iso_a3) |\n"
              f"| Topology (shapely) | {topo_status}; invalid geometries {0 if not len(tv) else int((~tv.is_valid).sum())}; overlapping pairs {len(to)}; enclosed gaps {len(tg)} |\n")
    sch = pd.DataFrame([dict(file=n, rows=len(d), columns=", ".join(d.columns)) for n, d in
                        [(k + ".csv", v) for k, v in p3.items() if k not in ("dq_excluded_entities",)]])
    if repro:
        _au = repro["audit"]
        repro_md = (f"The real Phase 3 pipeline was also re-run in a temporary copy: {repro['summary']}. "
                    f"Output comparison ({len(_au)} files; method in section 11 and in `data/phase4/phase3_reproduction_audit.csv`): "
                    f"{int((_au.status == IDENTICAL).sum())} byte-identical, "
                    f"{int((_au.status == LINE_ENDINGS_ONLY).sum())} identical after converting Windows line endings (CRLF) to LF in memory, "
                    f"{int((~_au.status.isin(ACCEPTED_REPRO)).sum())} with real differences. "
                    "Only line endings are ignored; values, headers, rows, row order, duplicates, encoding and missing or extra files are compared strictly. "
                    "The approved files were never modified.")
    else:
        repro_md = "The temporary-copy reproduction was skipped (recorded as SKIPPED, not passed)."
    p3_md = (f"The unchanged Phase 3 `run_validation()` was executed against the shipped Phase 3 files (read-only): **{int(p3v.passed.sum())}/{len(p3v)} checks passed**. "
             + repro_md + "\n\n" + md_counts(p3v))
    if use_browser:
        render_md = (f"All {len(render_rows)} maps were opened in headless Chromium (Playwright). Polygons drawn, colours, polygon size sanity, year labels and screenshots were tested (tests R1-R6 in section 11). "
                     f"Screenshots: `reports/phase4/maps/*.png`; results: `data/phase4/phase4_render_results.csv`. Base-layer stand-in used in {sum(bool(r['base_layer_stand_in_used']) for r in render_rows)} of {len(render_rows)} renders.")
    else:
        render_md = (f"**BROWSER RENDERING WAS NOT VERIFIED IN THIS RUN ({browser_status}).** Reason: {browser_reason}. "
                     "Every browser test (R1-R6) is listed in section 11 as " + browser_status + ", not as passed. "
                     "Any `.png` screenshots or `phase4_render_results.csv` that exist on disk come from an earlier run and were NOT regenerated or re-checked here. "
                     "To run the browser tests: `pip install -r requirements-phase4.txt`, then `python -m playwright install chromium`, then `python run_phase4.py`.")
    limits = (("- Rendering was tested in headless Chromium (not necessarily on your own PC). Plotly itself is cross-platform.\n" if use_browser else "- Browser rendering was NOT tested in this run.\n")
              + "- If there is no internet during the browser test, the invisible base-layer download is replaced by an empty stand-in. The maps hide the base layer, so the drawn result is the same; opening the maps on a PC needs internet once for that invisible file.\n"
              "- Boundary correctness (where borders are drawn) is not judged; only structure, validity and matching are verified. Gap locations are inferred from coordinates.\n"
              "- Units remain PROVISIONAL and the pre-primary indicator remains UNVERIFIED, exactly as in Phase 3.\n"
              "- The African-territory classification used in finding F1 (REU, SHN, IOT, ATF) follows my knowledge of the UN M49 geoscheme and should be confirmed by you.\n")
    write_report(REPORTS / "PHASE4_VALIDATION_REPORT.md", dict(
        tests=tests, integrity_summary=f"{int((after.status == 'UNCHANGED').sum())} of {len(after)} files that existed before Phase 4 are byte-identical after the run (SHA-256), including all raw datasets, all Phase 3 outputs and all Phase 2/3 source code. {int((after.status == 'UPDATED (approved)').sum())} file (root README.md) was deliberately updated at your request (see data/phase4/approved_documentation_updates.csv).",
        findings_md="\n\n".join(findings), baseline=pd.read_csv(BASELINE_FILE), schemas=sch, feature_audit=fa, geo_summary_md=geo_md, code_matching=cm,
        reconciliation=rec, headline=str(hc), coverage=cov, unmapped_summary=us, names=names, map_index=mi.drop(columns=[c for c in ["png"] if c in mi]),
        render_md=render_md, phase3_md=p3_md, limits_md=limits))
    c = R.counts()
    print(f"[9/9] DONE. Phase 4 tests: {summary_line(c)}. Report: {REPORTS / 'PHASE4_VALIDATION_REPORT.md'}")
    if c["FAILED"]:
        print("RESULT: FAILED - see data/phase4/phase4_test_results.csv")
        sys.exit(1)
    if c["SKIPPED"] or c["BLOCKED"]:
        print("RESULT: INCOMPLETE - some required tests did not run (they are NOT counted as passed). Phase 4 cannot be approved from this run.")
        sys.exit(2)
    print("RESULT: ALL TESTS PASSED")
    sys.exit(0)


def md_counts(p3v):
    g = p3v.groupby("confirms").agg(checks=("passed", "size"), passed=("passed", "sum")).reset_index()
    return "| group | checks | passed |\n|---|---|---|\n" + "\n".join(f"| {r.confirms} | {r.checks} | {r.passed} |" for r in g.itertuples())


if __name__ == "__main__":
    main()
