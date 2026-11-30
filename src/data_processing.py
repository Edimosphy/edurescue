"""EduRescue - Phase 3: clean and integrate the raw datasets.

Reads data/raw/ (never modified) and writes cleaned tables to data/processed/.
Rules: ISO3 joins only, missing values are never filled or set to zero,
observation years are always kept, no indicator is scored or combined here.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
GEO_FILE = "custom_geo.json"

# The 54 UN-member African states (ISO3). Used only to label map features.
UN_AFRICAN_STATES = set(
    "DZA AGO BEN BWA BFA BDI CMR CPV CAF TCD COM COG COD CIV DJI EGY GNQ ERI SWZ ETH GAB GMB GHA GIN GNB "
    "KEN LSO LBR LBY MDG MWI MLI MRT MUS MAR MOZ NAM NER NGA RWA STP SEN SYC SLE SOM ZAF SSD SDN TZA TGO "
    "TUN UGA ZMB ZWE".split()
)

BASIC = "basic_edu_share.csv"
LAYS = "learning_adjusted_years.csv"
OOS = "out_of_school_children.csv"
GENDER = "gender_edu_gap.csv"
NOSCHOOL = "children-not-in-school.csv"
PCT = "percent (0-100)"
OOS_COL = "Out-of-school children, adolescents and youth of primary and secondary school age, {} (number)"
NET = "Combined total net enrolment rate, {}, {}"
TERT = "Combined gross enrolment ratio for tertiary education, {}"


UNIT_HEADER = "stated in column header/indicator name; NOT yet verified against dataset documentation"
UNIT_INFERRED = "PROVISIONAL - inferred from column name and value range; NOT verified against dataset documentation"


def _i(id_, label, unit, file, column, group, status="supplied", note=""):
    unit_status = UNIT_INFERRED if unit.startswith(("percent", "unverified")) else UNIT_HEADER
    return dict(indicator_id=id_, label=label, unit=unit, unit_status=unit_status, unit_verified=False,
                source_file=file, source_column=column, group=group, status=status, note=note)


INDICATORS = [
    _i("no_formal_education_share", "Share of population with no formal education", PCT, BASIC,
       "Share of population with no formal education, 1820-2020", "basic_education_share"),
    _i("some_formal_education_share", "Share of population with some formal education", PCT, BASIC,
       "Share of population with some formal education, 1820-2020", "basic_education_share"),
    _i("lays", "Learning-Adjusted Years of School", "years", LAYS,
       "Learning-Adjusted Years of School", "lays"),
    _i("oos_children_male", "Out-of-school children/adolescents/youth, primary+secondary age, male", "number of people",
       OOS, OOS_COL.format("male"), "out_of_school_counts", note="Raw count; no age-specific population denominator."),
    _i("oos_children_female", "Out-of-school children/adolescents/youth, primary+secondary age, female", "number of people",
       OOS, OOS_COL.format("female"), "out_of_school_counts", note="Raw count; no age-specific population denominator."),
    _i("net_enrolment_primary_female", "Net enrolment rate, primary, female", PCT, GENDER,
       NET.format("primary", "female"), "gender_primary"),
    _i("net_enrolment_primary_male", "Net enrolment rate, primary, male", PCT, GENDER,
       NET.format("primary", "male"), "gender_primary"),
    _i("net_enrolment_secondary_female", "Net enrolment rate, secondary, female", PCT, GENDER,
       NET.format("secondary", "female"), "gender_secondary"),
    _i("net_enrolment_secondary_male", "Net enrolment rate, secondary, male", PCT, GENDER,
       NET.format("secondary", "male"), "gender_secondary"),
    _i("gross_enrolment_tertiary_female", "Gross enrolment ratio, tertiary, female", PCT, GENDER,
       TERT.format("female"), "gender_tertiary"),
    _i("gross_enrolment_tertiary_male", "Gross enrolment ratio, tertiary, male", PCT, GENDER,
       TERT.format("male"), "gender_tertiary"),
    _i("pre_primary_age_UNVERIFIED", "Pre-primary age (definition, unit and source NOT verified)",
       "unverified (values 0-100)", NOSCHOOL, "Pre-primary age", "pre_primary_unverified", status="unverified",
       note="Excluded from EVI and recommendations until verified."),
]
DERIVED_TOTAL = dict(indicator_id="oos_children_total", label="Out-of-school, primary+secondary age, total (male + female)",
                     unit="number of people", unit_status=UNIT_HEADER, unit_verified=False, source_file=OOS, source_column="derived: male + female",
                     group="out_of_school_counts", status="derived",
                     note="Only where male and female counts both exist for the same year.")


GENDER_PAIRS = [
    ("primary (net enrolment)", "net_enrolment_primary_female", "net_enrolment_primary_male"),
    ("secondary (net enrolment)", "net_enrolment_secondary_female", "net_enrolment_secondary_male"),
    ("tertiary (gross enrolment)", "gross_enrolment_tertiary_female", "gross_enrolment_tertiary_male"),
]
COUNTERPART = {}
for _lvl, _f, _m in GENDER_PAIRS:
    COUNTERPART[_f], COUNTERPART[_m] = _m, _f
COUNTERPART["oos_children_male"], COUNTERPART["oos_children_female"] = "oos_children_female", "oos_children_male"


# ---------------------------------------------------------------- helpers
def sha256_dir(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*")) if p.is_file()}


def load_master():
    with open(RAW / GEO_FILE, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    rows = []
    for ft in feats:
        p = ft["properties"]
        sovereign = p["iso_a3"] in UN_AFRICAN_STATES
        rows.append(dict(
            iso3=p["iso_a3"], country=p["name_en"], map_short_name=p["name"], subregion=p["subregion"],
            feature_type="UN member state" if sovereign else "Additional geographic feature (not a UN member state)",
            is_sovereign_state=sovereign,
            map_note={"ESH": "Western Sahara: disputed territory.",
                      "MYT": "Mayotte: French overseas department, claimed by Comoros."}.get(p["iso_a3"], ""),
        ))
    master = pd.DataFrame(rows).sort_values("iso3").reset_index(drop=True)
    assert master["iso3"].is_unique
    return master


def exclusion_reason(code, geo_codes):
    if pd.isna(code) or code == "OWID_WRL":
        return "Aggregate or region (no country ISO3 code)"
    if code in UN_AFRICAN_STATES and code not in geo_codes:
        return "African UN member state with no map polygon (saved separately)"
    return "Not an African country in the master list"


def to_long(df, inds):
    """Wide source columns -> one row per (code, year, indicator). Missing cells are dropped, never filled."""
    parts, dropped = [], {}
    for ind in inds:
        sub = df[["Code", "Entity", "Year", ind["source_column"]]].rename(
            columns={"Code": "iso3", "Entity": "source_entity", "Year": "year", ind["source_column"]: "value"})
        dropped[ind["indicator_id"]] = int(sub["value"].isna().sum())
        sub = sub.dropna(subset=["value"]).copy()
        sub["indicator_id"] = ind["indicator_id"]
        sub["unit"] = ind["unit"]
        sub["unit_status"] = ind["unit_status"]
        sub["source_file"] = ind["source_file"]
        sub["status"] = ind["status"]
        sub["derived"] = False
        parts.append(sub)
    return pd.concat(parts, ignore_index=True), dropped


def add_zero_review_flags(long):
    """Keep every zero. Only FLAG zeros that look worth a human look; nothing is removed or changed."""
    long = long.reset_index(drop=True)
    pos = (long["value"] > 0).rename("_pos")
    earlier_pos = pos.groupby([long["iso3"], long["indicator_id"]]).transform(lambda x: x.cummax().shift(1, fill_value=False))
    z = long[long["is_zero_value"]][["iso3", "year", "indicator_id"]].copy()
    z["_k"] = z.index
    z["cp_id"] = z["indicator_id"].map(COUNTERPART)
    cp = long[["iso3", "year", "indicator_id", "value"]].rename(columns={"indicator_id": "cp_id", "value": "cp_value"})
    z = z.merge(cp, on=["iso3", "year", "cp_id"], how="left")
    cp_nonzero = pd.Series(False, index=long.index)
    cp_nonzero.loc[z["_k"]] = (z["cp_value"].notna() & (z["cp_value"] != 0)).values
    flag_a = long["is_zero_value"] & earlier_pos
    flag_b = long["is_zero_value"] & cp_nonzero
    long["review_flag"] = ""
    long.loc[flag_a, "review_flag"] = "zero_after_earlier_positive_value"
    long.loc[flag_b & ~flag_a, "review_flag"] = "zero_while_other_sex_nonzero_same_year"
    long.loc[flag_a & flag_b, "review_flag"] = "zero_after_earlier_positive_value;zero_while_other_sex_nonzero_same_year"
    return long


def build_gender_pairs(long, master):
    """Female/male values from the SAME country and year only. Nothing is aligned by discarding data."""
    rows = []
    for level, f_id, m_id in GENDER_PAIRS:
        f = long[long.indicator_id == f_id][["iso3", "year", "value"]].rename(columns={"value": "female"})
        m = long[long.indicator_id == m_id][["iso3", "year", "value"]].rename(columns={"value": "male"})
        both = f.merge(m, on=["iso3", "year"])
        best = both.sort_values("year").groupby("iso3").tail(1).set_index("iso3")
        fl, ml = f.groupby("iso3").year.max(), m.groupby("iso3").year.max()
        for _, c in master.iterrows():
            iso = c["iso3"]
            fy, my = fl.get(iso), ml.get(iso)
            if iso in best.index:
                b = best.loc[iso]
                status = "same-year female/male pair available"
                note = "" if (fy == my == b["year"]) else "matched year is older than the latest year of at least one sex"
                row = dict(matched_year=int(b["year"]), female_value_at_matched_year=b["female"], male_value_at_matched_year=b["male"])
            else:
                row = dict(matched_year=None, female_value_at_matched_year=None, male_value_at_matched_year=None)
                if fy is None and my is None:
                    status, note = "CANNOT be calculated: no data for either sex", ""
                elif fy is None or my is None:
                    status, note = "CANNOT be calculated: only one sex reported", ""
                else:
                    status, note = "CANNOT be calculated: no year with both female and male values", ""
            rows.append(dict(iso3=iso, country=c["country"], level=level,
                             female_latest_year=fy, male_latest_year=my,
                             latest_years_differ=(fy is not None and my is not None and fy != my),
                             **row, status=status, note=note))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pipeline
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    hash_before = sha256_dir(RAW)
    master = load_master()
    geo_codes = set(master["iso3"])
    name_of = dict(zip(master["iso3"], master["country"]))

    long_parts, unmapped_parts = [], []
    presence, source_rows_mapped = {}, {}
    excluded, code_match, name_diffs, load_stats = [], [], [], []
    files = sorted({i["source_file"] for i in INDICATORS}, key=[BASIC, LAYS, OOS, GENDER, NOSCHOOL].index)

    for fname in files:
        df = pd.read_csv(RAW / fname)
        inds = [i for i in INDICATORS if i["source_file"] == fname]
        dup_keys = int(df.duplicated(["Entity", "Code", "Year"]).sum())
        full_dups = int(df.duplicated().sum())
        reason = df["Code"].map(lambda c: "MAPPED" if c in geo_codes else exclusion_reason(c, geo_codes))
        # exclusion log (one line per entity)
        ex = df[reason != "MAPPED"].assign(reason=reason[reason != "MAPPED"])
        for (ent, code, why), g in ex.groupby(["Entity", ex["Code"].fillna("(none)"), "reason"]):
            excluded.append(dict(source_file=fname, entity=ent, code=code, reason=why, rows_removed=len(g)))
        mapped, unmapped = df[reason == "MAPPED"], df[reason.str.startswith("African UN member")]
        presence[fname] = set(mapped["Code"])
        l_mapped, dropped = to_long(mapped, inds)
        all_blank = int(mapped[[i["source_column"] for i in inds]].isna().all(axis=1).sum())
        long_parts.append(l_mapped)
        if len(unmapped):
            l_un, _ = to_long(unmapped, inds)
            unmapped_parts.append(l_un)
        for ind in inds:
            load_stats.append(dict(indicator_id=ind["indicator_id"], source_file=fname,
                                   source_rows_total=len(df), source_rows_mapped=len(mapped),
                                   missing_cells_dropped=dropped[ind["indicator_id"]],
                                   source_rows_all_indicators_blank=all_blank,
                                   duplicate_keys_in_file=dup_keys, fully_duplicated_rows=full_dups))
        # code matching
        present = set(mapped["Code"])
        code_match.append(dict(
            source_file=fname, codes_in_file=int(df["Code"].nunique()), master_codes=len(geo_codes),
            master_codes_present=len(present), master_codes_absent=len(geo_codes - present),
            absent_codes=" ".join(sorted(geo_codes - present)),
            african_codes_without_polygon_present=" ".join(sorted(set(unmapped["Code"]))),
            rows_removed=int((reason != "MAPPED").sum())))
        nd = mapped[["Entity", "Code"]].drop_duplicates()
        nd = nd.assign(standard_name=nd["Code"].map(name_of))
        for _, r in nd[nd["Entity"] != nd["standard_name"]].iterrows():
            name_diffs.append(dict(source_file=fname, iso3=r["Code"], source_name=r["Entity"], standard_name=r["standard_name"]))

    long = pd.concat(long_parts, ignore_index=True)
    # derived total out-of-school (only where both sexes exist for the same year)
    m = long[long.indicator_id == "oos_children_male"][["iso3", "year", "value"]].rename(columns={"value": "male"})
    f = long[long.indicator_id == "oos_children_female"][["iso3", "year", "value"]].rename(columns={"value": "female"})
    tot = m.merge(f, on=["iso3", "year"])
    tot = pd.DataFrame(dict(iso3=tot.iso3, source_entity=tot.iso3.map(name_of), year=tot.year, value=tot.male + tot.female,
                            indicator_id="oos_children_total", unit=DERIVED_TOTAL["unit"], source_file=OOS,
                            status="derived", derived=True, unit_status=UNIT_HEADER))
    long = pd.concat([long, tot], ignore_index=True)
    long["country"] = long["iso3"].map(name_of)
    long["is_zero_value"] = long["value"] == 0
    cols = ["iso3", "country", "year", "indicator_id", "value", "unit", "unit_status", "source_file", "status", "derived",
            "is_zero_value"]
    long = long[cols].sort_values(["iso3", "indicator_id", "year"]).reset_index(drop=True)
    long = add_zero_review_flags(long)

    registry = pd.DataFrame(INDICATORS + [DERIVED_TOTAL])

    # latest observation per country and indicator (each indicator keeps its own year)
    latest = long.groupby(["iso3", "indicator_id"], as_index=False).tail(1).reset_index(drop=True)
    latest = latest.merge(master[["iso3", "subregion"]], on="iso3")
    vals = latest.pivot(index="iso3", columns="indicator_id", values="value")
    yrs = latest.pivot(index="iso3", columns="indicator_id", values="year")
    wide = master[["iso3", "country", "feature_type"]].set_index("iso3")
    for ind_id in registry["indicator_id"]:
        wide[ind_id] = vals[ind_id] if ind_id in vals else float("nan")
        wide[ind_id + "_year"] = yrs[ind_id] if ind_id in yrs else float("nan")
    wide = wide.reset_index()

    # unmapped African countries (Mauritius, Seychelles): kept separately
    unmapped = pd.concat(unmapped_parts, ignore_index=True) if unmapped_parts else pd.DataFrame()
    if len(unmapped):
        unmapped = unmapped.rename(columns={"source_entity": "country"})
        unmapped["is_zero_value"] = unmapped["value"] == 0
        unmapped = unmapped[["iso3", "country", "year", "indicator_id", "value", "unit", "unit_status", "source_file",
                             "status", "is_zero_value"]]
        unmapped = unmapped.sort_values(["iso3", "indicator_id", "year"])

    # ---------------- data-quality tables
    reg = registry.set_index("indicator_id")
    stats = pd.DataFrame(load_stats).set_index("indicator_id")
    rows = []
    for ind_id, g in long.groupby("indicator_id"):
        lt = latest[latest.indicator_id == ind_id]
        rows.append(dict(
            indicator_id=ind_id, status=reg.loc[ind_id, "status"], source_file=reg.loc[ind_id, "source_file"],
            unit=reg.loc[ind_id, "unit"], countries_with_data=g.iso3.nunique(),
            countries_without_data=len(master) - g.iso3.nunique(), observations=len(g),
            year_min=int(g.year.min()), year_max=int(g.year.max()),
            latest_year_min=int(lt.year.min()), latest_year_median=float(lt.year.median()), latest_year_max=int(lt.year.max()),
            countries_latest_before_2010=int((lt.year < 2010).sum()),
            missing_cells_dropped=int(stats.loc[ind_id, "missing_cells_dropped"]) if ind_id in stats.index else 0,
            zero_values=int(g.is_zero_value.sum()), latest_value_is_zero=int(lt.is_zero_value.sum())))
    cov = pd.DataFrame(rows)
    cov["_o"] = cov.indicator_id.map({k: n for n, k in enumerate(registry.indicator_id)})
    cov = cov.sort_values("_o").drop(columns="_o")

    groups = [g for g in registry["group"].unique()]
    cc = master[["iso3", "country", "feature_type"]].copy()
    for grp in groups:
        ids = registry[(registry.group == grp) & (registry.status != "derived")].indicator_id
        cc["has_" + grp] = cc.iso3.isin(long[long.indicator_id.isin(ids)].groupby("iso3").indicator_id.nunique()
                                       .loc[lambda s: s == len(ids)].index)
    verified = [g for g in groups if g != "pre_primary_unverified"]
    cc["n_verified_groups_available"] = cc[["has_" + g for g in verified]].sum(axis=1)
    cc["n_verified_groups_possible"] = len(verified)

    # ---------------- missing-data accounting (absence is never read as completeness)
    ls = pd.DataFrame(load_stats).set_index("indicator_id")
    acc_rows, status_cols = [], {}
    for ind in INDICATORS:
        i = ind["indicator_id"]
        obs = set(long[long.indicator_id == i].iso3)
        in_file = presence[ind["source_file"]]
        status_cols[i] = master.iso3.map(lambda c: "observed" if c in obs else (
            "MISSING: country in source file but every value blank" if c in in_file
            else "MISSING: country absent from source file"))
        acc_rows.append(dict(
            indicator_id=i, source_file=ind["source_file"], map_features=len(master),
            countries_with_observation=len(obs), countries_missing_all_blank_in_file=len(in_file - obs),
            countries_missing_absent_from_file=len(geo_codes - in_file),
            source_country_year_rows=int(ls.loc[i, "source_rows_mapped"]), observed_cells=int((long.indicator_id == i).sum()),
            blank_cells_in_existing_rows=int(ls.loc[i, "missing_cells_dropped"]),
            countries_missing_total=len(geo_codes - obs)))
    tot_ids = set(long[long.indicator_id == "oos_children_total"].iso3)
    status_cols["oos_children_total"] = master.iso3.map(
        lambda c: "observed (derived)" if c in tot_ids else "MISSING: no year with both male and female counts")
    matrix = master[["iso3", "country", "feature_type"]].copy()
    for k, v in status_cols.items():
        matrix[k] = v.values
    matrix["n_indicators_missing"] = matrix.drop(columns=["iso3", "country", "feature_type"]).apply(
        lambda r: sum(str(x).startswith("MISSING") for x in r), axis=1)
    missing_acc = pd.DataFrame(acc_rows)
    gender_pairs = build_gender_pairs(long, master)
    zero_review = long[long.review_flag != ""].drop(columns=["unit", "unit_status"])

    # write
    master.to_csv(OUT / "africa_master_countries.csv", index=False)
    registry.to_csv(OUT / "indicator_registry.csv", index=False)
    long.to_csv(OUT / "observations_long.csv", index=False)
    latest.drop(columns="subregion").to_csv(OUT / "latest_observations_long.csv", index=False)
    wide.to_csv(OUT / "latest_observations_wide.csv", index=False)
    (unmapped if len(unmapped) else pd.DataFrame()).to_csv(OUT / "unmapped_african_observations.csv", index=False)
    cov.to_csv(OUT / "dq_indicator_coverage.csv", index=False)
    cc.to_csv(OUT / "dq_country_coverage.csv", index=False)
    pd.DataFrame(code_match).to_csv(OUT / "dq_code_matching.csv", index=False)
    pd.DataFrame(excluded).to_csv(OUT / "dq_excluded_entities.csv", index=False)
    pd.DataFrame(name_diffs).to_csv(OUT / "dq_name_differences.csv", index=False)
    pd.DataFrame(load_stats).drop_duplicates("source_file")[
        ["source_file", "source_rows_total", "source_rows_mapped", "source_rows_all_indicators_blank",
         "duplicate_keys_in_file", "fully_duplicated_rows"]].to_csv(OUT / "dq_file_summary.csv", index=False)
    missing_acc.to_csv(OUT / "dq_missing_accounting.csv", index=False)
    matrix.to_csv(OUT / "dq_country_indicator_matrix.csv", index=False)
    gender_pairs.to_csv(OUT / "gender_same_year_pairs.csv", index=False)
    zero_review.to_csv(OUT / "dq_zero_review.csv", index=False)

    hash_after = sha256_dir(RAW)
    pd.DataFrame([dict(file=k, sha256=v, unchanged_after_run=hash_after.get(k) == v) for k, v in hash_before.items()]
                 ).to_csv(OUT / "raw_checksums.csv", index=False)
    return dict(master=master, registry=registry, long=long, latest=latest, wide=wide, unmapped=unmapped,
                coverage=cov, country_coverage=cc, code_match=pd.DataFrame(code_match),
                hash_before=hash_before, hash_after=hash_after, load_stats=pd.DataFrame(load_stats),
                excluded=pd.DataFrame(excluded), missing_accounting=missing_acc, matrix=matrix,
                gender_pairs=gender_pairs, zero_review=zero_review)
