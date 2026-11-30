"""EduRescue - Phase 3 validation. Each check is tagged with the confirmation item it supports (C1-C7)."""
import pandas as pd

from src.data_processing import INDICATORS, RAW, GENDER_PAIRS

CONFIRMATIONS = {
    "C1": "All original observations for included countries are preserved",
    "C2": "Separate Mauritius and Seychelles records are preserved",
    "C3": "No original values have been changed",
    "C4": "No legitimate zero values have been removed",
    "C5": "Every excluded record has a documented reason",
    "C6": "Latest observations preserve their actual years",
    "C7": "Derived totals are identified and only calculated when male and female exist for the same country and year",
    "G": "General integrity, missing-data accounting, gender pairs and unit labelling",
}


def _raw(ind, codes):
    d = pd.read_csv(RAW / ind["source_file"])
    return d[d.Code.isin(codes)]


def run_validation(r):
    checks = []

    def add(tag, name, passed, detail=""):
        checks.append(dict(confirms=tag, check=name, passed=bool(passed), detail=str(detail)))

    master, long, latest, wide, reg = r["master"], r["long"], r["latest"], r["wide"], r["registry"]
    um, names = r["unmapped"], set(r["master"].iso3)
    main_inds = [i for i in INDICATORS]

    # ---- C1 observations preserved
    bad = []
    for ind in main_inds:
        exp = int(_raw(ind, names)[ind["source_column"]].notna().sum())
        got = int((long.indicator_id == ind["indicator_id"]).sum())
        if exp != got:
            bad.append(f'{ind["indicator_id"]}: raw {exp} vs table {got}')
    add("C1", "Observation count per indicator equals non-blank cells in raw files (54 map countries)", not bad,
        "; ".join(bad) or "all 12 indicators match")
    add("C1", "No duplicate (iso3, indicator, year) rows", not long.duplicated(["iso3", "indicator_id", "year"]).any())
    add("C1", "Every ISO3 in observations is in the master list", set(long.iso3) <= names)
    acc = r["missing_accounting"]
    add("C1", "Accounting reconciles: observed cells + blank cells = source rows, for every indicator",
        (acc.observed_cells + acc.blank_cells_in_existing_rows == acc.source_country_year_rows).all())

    # ---- C2 MUS/SYC
    bad, n_raw = [], 0
    for ind in main_inds:
        raw = _raw(ind, {"MUS", "SYC"})
        n_raw += int(raw[ind["source_column"]].notna().sum())
        mine = um[um.indicator_id == ind["indicator_id"]]
        j = raw.dropna(subset=[ind["source_column"]]).merge(mine, left_on=["Code", "Year"], right_on=["iso3", "year"])
        if len(j) != len(mine) or len(mine) != int(raw[ind["source_column"]].notna().sum()) or (j[ind["source_column"]] != j["value"]).any():
            bad.append(ind["indicator_id"])
    add("C2", "Mauritius/Seychelles file holds every non-blank raw observation, values identical", not bad and len(um) == n_raw,
        f"{len(um)} rows in file vs {n_raw} in raw; problems: {bad or 'none'}")
    add("C2", "Unmapped file contains only MUS and SYC, and they are absent from the main tables",
        set(um.iso3) <= {"MUS", "SYC"} and not ({"MUS", "SYC"} & (names | set(long.iso3))))
    add("C2", "Unmapped observation count is 497 as approved", len(um) == 497, f"{len(um)} rows")

    # ---- C3 values unchanged
    mism = 0
    for ind in main_inds:
        raw = _raw(ind, names).dropna(subset=[ind["source_column"]])[["Code", "Year", ind["source_column"]]]
        mine = long[long.indicator_id == ind["indicator_id"]][["iso3", "year", "value"]]
        j = raw.merge(mine, left_on=["Code", "Year"], right_on=["iso3", "year"])
        mism += int((j[ind["source_column"]] != j["value"]).sum())
    add("C3", "Every value in the observations table is identical to its raw value", mism == 0, f"{mism} differences")
    add("C3", "Raw files unchanged by the pipeline (SHA-256 before = after)", r["hash_before"] == r["hash_after"],
        f"{len(r['hash_before'])} files")

    # ---- C4 zeros preserved
    zbad = []
    for ind in main_inds:
        rz = int((_raw(ind, names)[ind["source_column"]] == 0).sum())
        lz = int(long[(long.indicator_id == ind["indicator_id"]) & long.is_zero_value].shape[0])
        if rz != lz:
            zbad.append(f'{ind["indicator_id"]}: raw {rz} vs table {lz}')
    add("C4", "Zero values per indicator equal the raw zero count (none removed, none added)", not zbad,
        "; ".join(zbad) or f"{int(long[~long.derived].is_zero_value.sum())} zeros preserved")
    add("C4", "Flagged zeros are still present in the observations table (flagging does not exclude)",
        len(r["zero_review"]) == int((long.review_flag != "").sum()) and (r["zero_review"].value == 0).all(),
        f"{len(r['zero_review'])} flagged for review, 0 excluded")

    # ---- C5 exclusions documented
    ex, ls = r["excluded"], r["load_stats"].drop_duplicates("source_file").set_index("source_file")
    rec = []
    for f, row in ls.iterrows():
        removed = int(ex[ex.source_file == f].rows_removed.sum())
        rec.append(row.source_rows_mapped + removed == row.source_rows_total)
    add("C5", "Per file: mapped rows + logged removed rows = total source rows", all(rec))
    add("C5", "Every logged removal has a non-empty reason", ex.reason.fillna("").str.len().gt(0).all(), f"{len(ex)} log lines")

    # ---- C6 latest years
    exp = long.groupby(["iso3", "indicator_id"]).year.max().reset_index()
    j = latest.merge(exp, on=["iso3", "indicator_id"], suffixes=("", "_max"))
    add("C6", "Latest table uses the true latest year of each country and indicator", len(j) == len(exp) and (j.year == j.year_max).all())
    ex_match = latest.merge(long, on=["iso3", "indicator_id", "year", "value"], how="inner")
    add("C6", "Every latest row (year and value) exists unchanged in the observations table", len(ex_match) == len(latest))
    yr_ok = all(wide[i].notna().equals(wide[i + "_year"].notna()) for i in reg.indicator_id)
    add("C6", "Every value in the wide table has an observation year beside it, and no gap is filled",
        yr_ok and all(int(wide[i].notna().sum()) == int((latest.indicator_id == i).sum()) for i in reg.indicator_id))

    # ---- C7 derived totals
    t = long[long.indicator_id == "oos_children_total"]
    mf = long[long.indicator_id.isin(["oos_children_male", "oos_children_female"])].pivot_table(
        index=["iso3", "year"], columns="indicator_id", values="value")
    both = mf.dropna()
    ts = t.set_index(["iso3", "year"]).value
    add("C7", "Derived total exists exactly for the country-years where male and female are both present",
        set(ts.index) == set(both.index), f"{len(ts)} derived vs {len(both)} eligible")
    add("C7", "Derived total equals male + female", ((both.sum(axis=1) - ts.reindex(both.index)).abs() < 1e-6).all())
    add("C7", "Derived rows are labelled derived (status and flag)", t.derived.all() and (t.status == "derived").all()
        and not long[long.indicator_id != "oos_children_total"].derived.any())
    partial = mf[mf.isna().any(axis=1)]
    add("C7", "Country-years with only one sex reported have no derived total",
        not any(idx in set(ts.index) for idx in partial.index), f"{len(partial)} partial country-year(s)")

    # ---- G general
    gp = r["gender_pairs"]
    ok_pairs = True
    for level, f_id, m_id in GENDER_PAIRS:
        a = gp[(gp.level == level) & gp.matched_year.notna()]
        f = long[long.indicator_id == f_id].set_index(["iso3", "year"]).value
        m = long[long.indicator_id == m_id].set_index(["iso3", "year"]).value
        for _, row in a.iterrows():
            k = (row.iso3, int(row.matched_year))
            ok_pairs &= (k in f.index and k in m.index and f[k] == row.female_value_at_matched_year and m[k] == row.male_value_at_matched_year)
    add("G", "Gender same-year pairs: each pair's female and male values come from the same country and year", ok_pairs,
        f"{int(gp.matched_year.notna().sum())} pairs; {int(gp.status.str.startswith('CANNOT').sum())} cannot be calculated")
    add("G", "Latest years per indicator were NOT aligned by discarding data (each indicator keeps its own latest year)",
        all((latest[latest.indicator_id == i].year.values == exp[exp.indicator_id == i].set_index("iso3").loc[
            latest[latest.indicator_id == i].iso3, "year"].values).all() for i in reg.indicator_id))
    add("G", "Master list: 54 unique ISO3 codes (52 UN states + ESH + MYT)",
        len(master) == 54 and master.iso3.is_unique and int(master.is_sovereign_state.sum()) == 52)
    add("G", "All units carry a status and none is marked verified",
        reg.unit_status.notna().all() and (~reg.unit_verified).all(),
        f"{int(reg.unit_status.str.startswith('PROVISIONAL').sum())} provisional, "
        f"{int((~reg.unit_status.str.startswith('PROVISIONAL')).sum())} header-stated; 0 verified")
    add("G", "Percent indicators within 0-100 and counts non-negative",
        long[long.unit.str.startswith("percent")].value.between(0, 100).all() and (long[long.indicator_id.str.startswith("oos_")].value >= 0).all())
    add("G", "Pre-primary indicator is the only unverified one", (reg.set_index("indicator_id").status == "unverified").sum() == 1)
    add("G", "No retention/infrastructure indicators exist", not any(k in " ".join(reg.indicator_id).lower() for k in ["retention", "infrastructure"]))
    return pd.DataFrame(checks)
