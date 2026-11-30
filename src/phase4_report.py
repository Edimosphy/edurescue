"""EduRescue - Phase 4: builds the Markdown validation report from the real output tables."""
import pandas as pd


def md(df, cols=None, n=None):
    d = df[cols] if cols else df
    d = d.head(n) if n else d
    d = d.fillna("").astype(str)
    return "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in d.values.tolist())


def write_report(path, ctx):
    c = ctx
    T = c["tests"]
    cnt = {k: int((T.status == k).sum()) for k in ("PASSED", "FAILED", "SKIPPED", "BLOCKED")}
    ntot = len(T)
    fails = T[T.status == "FAILED"]
    notrun = T[T.status.isin(["SKIPPED", "BLOCKED"])]
    f = c["feature_audit"]
    s = []
    A = s.append
    A("# EduRescue - Phase 4 Validation Report\n")
    A("GeoJSON validation, country-code matching and choropleth-map verification. Scope: Phase 4 only. No EVI was calculated, no ranking, no dashboard.\n")
    A(f"**Test results: {cnt['PASSED']} passed, {cnt['FAILED']} failed, {cnt['SKIPPED']} skipped, {cnt['BLOCKED']} blocked (total {ntot}).**")
    if cnt["FAILED"] or cnt["SKIPPED"] or cnt["BLOCKED"]:
        A("\n**Overall status: NOT COMPLETE.** " + (f"{cnt['FAILED']} test(s) failed. " if cnt["FAILED"] else "") +
          (f"{cnt['SKIPPED'] + cnt['BLOCKED']} required test(s) did not run (skipped/blocked) and are NOT counted as passed. " if cnt["SKIPPED"] + cnt["BLOCKED"] else "") + "See section 11.")
    else:
        A("\n**Overall status: every test was executed and passed.**")
    A(f"\n**Phase 3 protection:** {c['integrity_summary']}\n")
    A("## 1. Findings that need your attention\n")
    A(c["findings_md"])
    A("\n## 2. Project inspection (what was actually found)\n")
    A("### Files received (46 files, SHA-256 frozen before any Phase 4 work: `data/phase4/phase3_baseline_checksums.csv`)\n")
    A(md(c["baseline"].groupby("role").size().rename("files").reset_index()))
    A("\n### Phase 3 schemas (read from the real files)\n")
    A(md(c["schemas"]))
    A("\n### Phase 3 validation scripts that exist\n- `src/validation.py` -> `run_validation()` (27 checks, tags C1-C7 and G)\n- `run_pipeline.py` (runs Phase 3 end to end and writes `validation_results.csv`)\n- `src/report_dq.py` (Phase 3 data-quality report)\n- `check_setup.py` (Phase 2 setup check)\n")
    A("### GeoJSON structure (`data/raw/custom_geo.json`)\n")
    A(f"FeatureCollection, {len(f)} features, no `crs` member (coordinates are longitude/latitude). Geometry types: {f.geometry_type.value_counts().to_dict()}. "
      f"Every feature has an `iso_a3` property (also name_en, name, admin, sovereignt, type, continent, subregion, label_x/label_y and about 150 other Natural Earth fields). `pop_est` is not used anywhere.\n")
    A("\n## 3. GeoJSON validation (all 54 features)\n")
    A(c["geo_summary_md"])
    A("\n## 4. Country-code matching against the actual Phase 3 files\n")
    A(md(c["code_matching"], ["phase3_file", "rows", "distinct_iso3", "iso3_not_in_geojson", "geojson_iso3_with_no_row_in_file", "as_expected"]))
    A("\nIndependent reconciliation with the ORIGINAL csv files (per indicator, section 5 of the audit CSV `phase4_observation_reconciliation.csv`):\n")
    A(md(c["reconciliation"].tail(1), ["raw_nonblank_for_geojson_countries", "phase3_observations_geojson_countries", "raw_nonblank_for_MUS_SYC", "phase3_unmapped_MUS_SYC", "matches"]))
    A(f"\nHeadline counts recomputed: {c['headline']}\n")
    A("\n## 5. Countries with missing or incomplete coverage\n")
    A(md(c["coverage"].groupby("coverage_class").size().rename("countries").reset_index()))
    A("\nPer-country detail: `data/phase4/phase4_country_coverage_audit.csv`; per country and indicator: `phase4_country_indicator_coverage.csv`; per indicator: `phase4_indicator_map_coverage.csv`; per exact year: `phase4_exact_year_availability.csv`.\n")
    A(md(c["coverage"][c["coverage"].coverage_class.str.startswith(("INCOMPLETE", "NO ", "NON-UN"))], ["iso3", "country", "coverage_class", "groups_absent", "missing_indicators"]))
    A("\n## 6. Unmapped observations (no polygon)\n")
    A(md(c["unmapped_summary"]))
    A("\nThey are kept separately, never drawn, and written into each map's footnote. See `phase4_unmapped_observations_audit.csv`.\n")
    A("\n## 7. Names and special classifications\n")
    n = c["names"]
    A(f"{int(n.name_en_equals_phase3_country.sum())}/54 map names equal the Phase 3 country name; {int(n.classification_consistent.sum())}/54 sovereign/non-sovereign classifications consistent; all 54 are continent Africa.\n")
    A(md(n[n.special_classification != ""], ["iso_a3", "geojson_name_en", "geojson_type", "geojson_sovereignt", "phase3_feature_type", "notes"]))
    A("\n## 8. Maps built from the real Phase 3 observations\n")
    A(md(c["map_index"]))
    A("\nOpen `reports/phase4/maps/index.html` in a browser to see all of them. Each map has an interactive `.html` and a `.png` screenshot.\n")
    A("\n## 9. Rendering evidence\n")
    A(c["render_md"])
    A("\n## 10. Phase 3 re-validation\n")
    A(c["phase3_md"])
    A("\n## 11. Phase 4 test results\n")
    g = T.groupby("category").agg(tests=("status", "size"), passed=("status", lambda x: int((x == "PASSED").sum())),
                                  failed=("status", lambda x: int((x == "FAILED").sum())), skipped=("status", lambda x: int((x == "SKIPPED").sum())),
                                  blocked=("status", lambda x: int((x == "BLOCKED").sum()))).reset_index()
    A(md(g))
    if len(notrun):
        A("\n**Tests that did NOT run (not counted as passed):**\n")
        A(md(notrun.groupby(["status", "category", "detail"]).size().rename("tests").reset_index()))
    if len(fails):
        A("\n**Failed tests:**\n")
        A(md(fails, ["test_id", "check", "detail"]))
    A("\nFull list: `data/phase4/phase4_test_results.csv`.\n")
    A("\n## 12. Limits of this validation\n")
    A(c["limits_md"])
    path.write_text("\n".join(s), encoding="utf-8")
