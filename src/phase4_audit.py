"""EduRescue - Phase 4: country-code matching, coverage, unmapped-observation and classification audits.

Reads the Phase 3 outputs (data/processed/) and the raw files (data/raw/) and the GeoJSON. Writes nothing itself;
run_phase4.py saves the returned tables into data/phase4/. Phase 3 files are never modified.
"""
import pandas as pd

from src.data_processing import INDICATORS, RAW, UN_AFRICAN_STATES, OUT as P3
from src.geo_validation import load_geojson

# African territories that have an ISO3 code but are not UN member states and have NO polygon in the GeoJSON
# (except ESH and MYT, which do). Classification follows the UN M49 geoscheme as far as I know it; it is used
# ONLY to look for African observations that Phase 3 set aside, never to change Phase 3 results.
AFRICAN_TERRITORY_CODES = {
    "ESH": "Western Sahara", "MYT": "Mayotte", "REU": "Reunion", "SHN": "Saint Helena, Ascension and Tristan da Cunha",
    "IOT": "British Indian Ocean Territory", "ATF": "French Southern Territories",
}
RAW_FILES = ["basic_edu_share.csv", "learning_adjusted_years.csv", "out_of_school_children.csv",
             "gender_edu_gap.csv", "children-not-in-school.csv"]

P3_TABLES_WITH_ISO3 = [  # (file, column holding the ISO3 code)
    "africa_master_countries.csv", "observations_long.csv", "latest_observations_long.csv",
    "latest_observations_wide.csv", "unmapped_african_observations.csv", "dq_country_coverage.csv",
    "dq_country_indicator_matrix.csv", "gender_same_year_pairs.csv", "dq_zero_review.csv",
]


def load_phase3():
    """Read the actual Phase 3 output files from disk (read-only)."""
    t = {n[:-4]: pd.read_csv(P3 / n) for n in P3_TABLES_WITH_ISO3}
    t["indicator_registry"] = pd.read_csv(P3 / "indicator_registry.csv")
    t["dq_name_differences"] = pd.read_csv(P3 / "dq_name_differences.csv")
    t["dq_excluded_entities"] = pd.read_csv(P3 / "dq_excluded_entities.csv")
    return t


# ---------------------------------------------------------------- 1. code matching against the actual Phase 3 files
def code_matching_audit(gj, p3):
    geo = {f["properties"]["iso_a3"] for f in gj["features"]}
    rows = []
    for name in P3_TABLES_WITH_ISO3:
        df = p3[name[:-4]]
        codes = df["iso3"].dropna().astype(str)
        present = set(codes)
        not_in_geo = sorted(present - geo)
        rows.append(dict(
            phase3_file=name, rows=len(df), distinct_iso3=len(present),
            rows_with_blank_iso3=int(df["iso3"].isna().sum()),
            iso3_not_uppercase_or_padded=int((codes != codes.str.strip().str.upper()).sum()),
            rows_whose_iso3_is_not_a_geojson_feature=int(codes.isin(not_in_geo).sum()),
            iso3_not_in_geojson=" ".join(not_in_geo),
            geojson_features_with_no_row_in_file=len(geo - present),
            geojson_iso3_with_no_row_in_file=" ".join(sorted(geo - present)),
            expected_pattern=("only MUS and SYC are expected outside the GeoJSON" if name.startswith("unmapped") else
                              "every code must be a GeoJSON feature"),
            as_expected=(set(not_in_geo) == {"MUS", "SYC"}) if name.startswith("unmapped") else (not not_in_geo)))
    return pd.DataFrame(rows)


def feature_join_audit(gj, p3):
    """For each of the 54 GeoJSON features: does it join to Phase 3, and how much data does it carry?"""
    long, master = p3["observations_long"], p3["africa_master_countries"]
    per = long.groupby("iso3").agg(observation_rows=("value", "size"), indicators_with_data=("indicator_id", "nunique"),
                                   first_year=("year", "min"), last_year=("year", "max"))
    rows = []
    for ft in gj["features"]:
        iso = ft["properties"]["iso_a3"]
        r = dict(iso_a3=iso, geojson_name_en=ft["properties"]["name_en"], in_phase3_master=iso in set(master.iso3),
                 observation_rows_in_phase3=int(per.observation_rows.get(iso, 0)),
                 indicators_with_data=int(per.indicators_with_data.get(iso, 0)),
                 first_year=per.first_year.get(iso), last_year=per.last_year.get(iso))
        rows.append(r)
    return pd.DataFrame(rows).sort_values("iso_a3").reset_index(drop=True)


def raw_code_audit(gj):
    """Independent look at the ORIGINAL csv files: every code that is not a GeoJSON feature is classified."""
    geo = {f["properties"]["iso_a3"] for f in gj["features"]}
    rows = []
    for fn in RAW_FILES:
        d = pd.read_csv(RAW / fn)
        # one line per (entity, code) not matched to a feature
        for (ent, code), g in d.groupby([d["Entity"], d["Code"].fillna("(none)")]):
            if code in geo:
                continue
            if code in UN_AFRICAN_STATES:
                cls = "AFRICAN UN MEMBER STATE with no polygon (kept separately in Phase 3)"
            elif code in AFRICAN_TERRITORY_CODES:
                cls = "AFRICAN TERRITORY (not a UN member state) - see finding F1"
            elif code == "(none)" or str(code).startswith("OWID_"):
                cls = "Aggregate / region (not a country)"
            else:
                cls = "Non-African country or territory"
            rows.append(dict(source_file=fn, entity=ent, code=code, classification=cls, source_rows=len(g)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. independent reconciliation with the raw files
def observation_reconciliation(gj, p3):
    geo = {f["properties"]["iso_a3"] for f in gj["features"]}
    long, um = p3["observations_long"], p3["unmapped_african_observations"]
    rows = []
    for ind in INDICATORS:
        d = pd.read_csv(RAW / ind["source_file"])
        col = ind["source_column"]
        nb = d[d[col].notna()]
        raw_geo = int(nb.Code.isin(geo).sum())
        raw_ms = int(nb.Code.isin(["MUS", "SYC"]).sum())
        p3_geo = int(((long.indicator_id == ind["indicator_id"]) & ~long.derived).sum())
        p3_ms = int((um.indicator_id == ind["indicator_id"]).sum())
        rows.append(dict(indicator_id=ind["indicator_id"], source_file=ind["source_file"],
                         raw_nonblank_for_geojson_countries=raw_geo, phase3_observations_geojson_countries=p3_geo,
                         raw_nonblank_for_MUS_SYC=raw_ms, phase3_unmapped_MUS_SYC=p3_ms,
                         matches=(raw_geo == p3_geo and raw_ms == p3_ms)))
    df = pd.DataFrame(rows)
    tot = dict(indicator_id="TOTAL", source_file="", **{c: int(df[c].sum()) for c in df.columns[2:6]},
               matches=bool(df.matches.all()))
    return pd.concat([df, pd.DataFrame([tot])], ignore_index=True)


def headline_counts(gj, p3):
    long, um = p3["observations_long"], p3["unmapped_african_observations"]
    return dict(supplied_mapped=int((~long.derived).sum()), derived=int(long.derived.sum()),
                unmapped_mus_syc=len(um), total_nonblank_african=int((~long.derived).sum()) + len(um),
                geojson_features=len(gj["features"]))


# ---------------------------------------------------------------- 3. unmapped observations (MUS / SYC and other African territories)
def unmapped_audit(gj, p3):
    um, reg = p3["unmapped_african_observations"], p3["indicator_registry"]
    geo = {f["properties"]["iso_a3"] for f in gj["features"]}
    g = um.sort_values("year").groupby(["iso3", "indicator_id"])
    out = g.agg(country=("country", "first"), observations=("value", "size"), first_year=("year", "min"),
                last_year=("year", "max"), zero_values=("is_zero_value", "sum")).reset_index()
    last = g.tail(1).set_index(["iso3", "indicator_id"])
    out["latest_value"] = [last.loc[(i, k), "value"] for i, k in zip(out.iso3, out.indicator_id)]
    out["status"] = out.indicator_id.map(reg.set_index("indicator_id").status)
    out["has_polygon_in_geojson"] = out.iso3.isin(geo)
    out["can_be_drawn_on_map"] = out.has_polygon_in_geojson
    out["map_treatment"] = "NOT DRAWN: no polygon in custom_geo.json. Listed in map footnotes and audit tables only."
    return out[["iso3", "country", "indicator_id", "status", "observations", "first_year", "last_year", "latest_value",
                "zero_values", "has_polygon_in_geojson", "can_be_drawn_on_map", "map_treatment"]]


def unmapped_summary(gj, p3):
    um = p3["unmapped_african_observations"]
    geo = {f["properties"]["iso_a3"] for f in gj["features"]}
    s = um.groupby("iso3").agg(country=("country", "first"), observations=("value", "size"),
                               indicators=("indicator_id", "nunique"), first_year=("year", "min"),
                               last_year=("year", "max"), zero_values=("is_zero_value", "sum")).reset_index()
    s["has_polygon_in_geojson"] = s.iso3.isin(geo)
    s["in_main_phase3_tables"] = s.iso3.isin(set(p3["observations_long"].iso3))
    return s


def african_territory_finding(gj, p3):
    """Finding F1: African territories (REU, SHN ...) present in the raw files but excluded in Phase 3 with the
    generic reason 'Not an African country in the master list'. Reported, NOT changed."""
    geo = {f["properties"]["iso_a3"] for f in gj["features"]}
    rows = []
    for ind in INDICATORS:
        d = pd.read_csv(RAW / ind["source_file"])
        col = ind["source_column"]
        for code, name in AFRICAN_TERRITORY_CODES.items():
            sub = d[(d.Code == code) & d[col].notna()]
            if len(sub):
                rows.append(dict(iso3=code, territory=name, indicator_id=ind["indicator_id"], source_file=ind["source_file"],
                                 nonblank_observations=len(sub), first_year=int(sub.Year.min()), last_year=int(sub.Year.max()),
                                 in_geojson=code in geo,
                                 phase3_treatment=("kept in main tables" if code in geo else
                                                   "excluded in Phase 3 (dq_excluded_entities.csv: 'Not an African country in the master list')"),
                                 included_in_approved_497_or_11011=code in geo))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. coverage audits
def _group_members(reg):
    r = reg[reg.status != "derived"]
    return {g: list(x.indicator_id) for g, x in r.groupby("group", sort=False)}


def country_indicator_coverage(gj, p3):
    """Long table: country x indicator, for the 54 features plus MUS and SYC (which have no polygon)."""
    long, um, reg, mx = p3["observations_long"], p3["unmapped_african_observations"], p3["indicator_registry"], p3["dq_country_indicator_matrix"]
    geo = {f["properties"]["iso_a3"]: f["properties"] for f in gj["features"]}
    master = p3["africa_master_countries"].set_index("iso3")
    ids = list(reg.indicator_id)
    reasons = mx.set_index("iso3")
    rows = []
    entities = [(i, True) for i in sorted(geo)] + [(i, False) for i in ["MUS", "SYC"]]
    src = pd.concat([long.assign(_src="mapped"), um.assign(_src="unmapped", derived=False)], ignore_index=True)
    grp = src.sort_values("year").groupby(["iso3", "indicator_id"])
    summary = grp.agg(n=("value", "size"), first_year=("year", "min"), last_year=("year", "max"),
                      n_zero=("is_zero_value", "sum")).reset_index().set_index(["iso3", "indicator_id"])
    lastv = grp.tail(1).set_index(["iso3", "indicator_id"]).value
    for iso, in_geo in entities:
        name = master.country.get(iso) if in_geo else um[um.iso3 == iso].country.iloc[0]
        for ind in ids:
            if (iso, ind) in summary.index:
                s = summary.loc[(iso, ind)]
                rows.append(dict(iso3=iso, country=name, in_geojson=in_geo, indicator_id=ind, status="observed",
                                 observations=int(s.n), first_year=int(s.first_year), last_year=int(s.last_year),
                                 latest_value=lastv.loc[(iso, ind)], zero_values=int(s.n_zero)))
            else:
                if in_geo:
                    why = reasons.loc[iso, ind]
                else:
                    why = ("MISSING: no derived total for unmapped countries (Phase 3 keeps unmapped raw observations only)"
                           if ind == "oos_children_total" else "MISSING: no observation in raw files")
                rows.append(dict(iso3=iso, country=name, in_geojson=in_geo, indicator_id=ind, status=why,
                                 observations=0, first_year=None, last_year=None, latest_value=None, zero_values=0))
    return pd.DataFrame(rows)


def country_coverage_summary(gj, p3, cov_long):
    """One row per country with a plain-language coverage class (see the report for definitions)."""
    reg = p3["indicator_registry"]
    groups = _group_members(reg)
    verified_groups = {g: m for g, m in groups.items() if g != "pre_primary_unverified"}
    geo = {f["properties"]["iso_a3"]: f["properties"] for f in gj["features"]}
    master = p3["africa_master_countries"].set_index("iso3")
    obs = cov_long[cov_long.status == "observed"]
    rows = []
    for iso, g in cov_long.groupby("iso3", sort=True):
        have = set(obs[obs.iso3 == iso].indicator_id)
        in_geo = bool(g.in_geojson.iloc[0])
        complete = [k for k, m in verified_groups.items() if all(i in have for i in m)]
        partial = [k for k, m in verified_groups.items() if any(i in have for i in m) and k not in complete]
        absent = [k for k, m in verified_groups.items() if not any(i in have for i in m)]
        verified_supplied = [i for i in reg[(reg.status == "supplied")].indicator_id]
        ftype = master.feature_type.get(iso, "UN member state (no polygon in GeoJSON)")
        sovereign = bool(master.is_sovereign_state.get(iso, True))
        n_ver = sum(i in have for i in verified_supplied)
        if not in_geo:
            cls = "NO POLYGON: has data but cannot be drawn on the map"
        elif not sovereign and not have:
            cls = "NON-UN FEATURE: no indicator data supplied (expected; shown separately)"
        elif len(complete) == len(verified_groups):
            cls = f"COMPLETE: all {len(verified_groups)} verified indicator groups present"
        elif not complete and not partial:
            cls = "NO VERIFIED DATA"
        else:
            cls = f"INCOMPLETE: {len(complete)} of {len(verified_groups)} verified groups complete"
        rows.append(dict(
            iso3=iso, country=g.country.iloc[0], in_geojson=in_geo,
            feature_type=ftype, geometry_type=(None if iso not in geo else
                                               next(f["geometry"]["type"] for f in gj["features"] if f["properties"]["iso_a3"] == iso)),
            coverage_class=cls, verified_groups_complete=len(complete), verified_groups_possible=len(verified_groups),
            groups_complete=" ".join(complete), groups_partial=" ".join(partial), groups_absent=" ".join(absent),
            supplied_indicators_observed=sum(i in have for i in reg[reg.status == "supplied"].indicator_id),
            supplied_indicators_possible=int((reg.status == "supplied").sum()),
            verified_supplied_indicators_observed=n_ver,
            verified_supplied_indicators_possible=len(verified_supplied) - 1,
            pre_primary_UNVERIFIED_observed="pre_primary_age_UNVERIFIED" in have,
            oos_total_derived_observed="oos_children_total" in have,
            missing_indicators=" ".join(i for i in reg.indicator_id if i not in have)))
    return pd.DataFrame(rows)


def indicator_map_coverage(gj, p3):
    """Per indicator: how many of the 54 features can be coloured on a LATEST map, and what years are involved."""
    lt, um, reg = p3["latest_observations_long"], p3["unmapped_african_observations"], p3["indicator_registry"]
    um_latest = um.sort_values("year").groupby(["iso3", "indicator_id"]).tail(1)
    rows = []
    for _, r in reg.iterrows():
        s = lt[lt.indicator_id == r.indicator_id]
        rows.append(dict(indicator_id=r.indicator_id, status=r.status, features_total=len(gj["features"]),
                         features_with_latest_value=len(s), features_missing=len(gj["features"]) - len(s),
                         features_with_zero_latest=int(s.is_zero_value.sum()),
                         latest_year_min=int(s.year.min()), latest_year_max=int(s.year.max()),
                         distinct_latest_years=s.year.nunique(),
                         MUS_SYC_with_data_not_drawn=int((um_latest.indicator_id == r.indicator_id).sum()),
                         different_years_across_countries=bool(s.year.nunique() > 1)))
    return pd.DataFrame(rows)


def exact_year_availability(gj, p3):
    """Per indicator and exact year: how many features can be coloured. Used to choose and test historical maps."""
    long, um = p3["observations_long"], p3["unmapped_african_observations"]
    a = long.groupby(["indicator_id", "year"]).agg(features_with_value=("iso3", "nunique"),
                                                   features_with_zero=("is_zero_value", "sum")).reset_index()
    a["features_with_positive_value"] = a.features_with_value - a.features_with_zero
    a["features_missing"] = len(gj["features"]) - a.features_with_value
    u = um.groupby(["indicator_id", "year"]).iso3.nunique().rename("MUS_SYC_with_value_not_drawn").reset_index()
    a = a.merge(u, on=["indicator_id", "year"], how="left").fillna({"MUS_SYC_with_value_not_drawn": 0})
    a["MUS_SYC_with_value_not_drawn"] = a["MUS_SYC_with_value_not_drawn"].astype(int)
    return a


# ---------------------------------------------------------------- 5. names and classification
def name_classification_audit(gj, p3):
    master = p3["africa_master_countries"].set_index("iso3")
    nd = p3["dq_name_differences"]
    variants = (nd.groupby("iso3").apply(lambda g: "; ".join(f"{s}: '{n}'" for s, n in zip(g.source_file, g.source_name)),
                                         include_groups=False))
    rows = []
    for ft in gj["features"]:
        p, iso = ft["properties"], ft["properties"]["iso_a3"]
        m = master.loc[iso]
        sovereign_geo = p["type"] == "Sovereign country" and iso in UN_AFRICAN_STATES
        notes = []
        if iso == "ESH":
            notes.append("Western Sahara: GeoJSON type 'Indeterminate' (disputed territory). Labelled separately; not a UN member state.")
        if iso == "MYT":
            notes.append(f"Mayotte: GeoJSON type 'Disputed', sovereignt='{p['sovereignt']}'. French overseas department, claimed by Comoros. Labelled separately; not a UN member state.")
        if p["name"] != p["name_en"]:
            notes.append(f"short map name '{p['name']}' differs from name_en (Phase 3 uses name_en)")
        if p["sovereignt"].lower() != p["admin"].lower():
            notes.append(f"sovereignt ('{p['sovereignt']}') differs from admin ('{p['admin']}')")
        elif p["sovereignt"] != p["admin"]:
            notes.append(f"sovereignt capitalisation differs ('{p['sovereignt']}' vs '{p['admin']}')")
        rows.append(dict(
            iso_a3=iso, geojson_name_en=p["name_en"], geojson_name=p["name"], geojson_admin=p["admin"],
            geojson_sovereignt=p["sovereignt"], geojson_type=p["type"], geojson_continent=p["continent"],
            geojson_region_un=p["region_un"], geojson_subregion=p["subregion"],
            phase3_country=m.country, phase3_subregion=m.subregion, phase3_feature_type=m.feature_type,
            phase3_is_sovereign_state=bool(m.is_sovereign_state),
            name_en_equals_phase3_country=p["name_en"] == m.country, subregion_equals_phase3=p["subregion"] == m.subregion,
            continent_is_Africa=p["continent"] == "Africa", region_un_is_Africa=p["region_un"] == "Africa",
            geojson_says_sovereign_and_in_UN_list=sovereign_geo,
            classification_consistent=(sovereign_geo == bool(m.is_sovereign_state)),
            special_classification="ESH/MYT" if iso in ("ESH", "MYT") else "",
            source_file_name_variants=variants.get(iso, ""), notes=" | ".join(notes)))
    return pd.DataFrame(rows).sort_values("iso_a3").reset_index(drop=True)
