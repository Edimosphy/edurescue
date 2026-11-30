"""
EduRescue - Phase 7: Country-Level Education Intelligence Module
Provides descriptive, evidence-grounded country profiles, registry-backed verification tiers,
exact Phase 5 weight reproduction and verification, coverage-separated subregion comparisons,
point-by-point historical inspection, and unmapped island state summaries.
Never fabricates data, uses arbitrary cut-offs, or fills NaNs with zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.vulnerability import PRIMARY_RAW_WEIGHTS


QUARANTINED_INDICATOR_ID = "pre_primary_age_UNVERIFIED"
PRIMARY_EVI_INDICATOR_IDS = {
    "lays",
    "net_enrolment_primary_female",
    "net_enrolment_primary_male",
    "net_enrolment_secondary_female",
    "net_enrolment_secondary_male",
    "gross_enrolment_tertiary_female",
    "gross_enrolment_tertiary_male",
}
MIN_SUBREGION_COMPARABLE_PEERS = 3
WEIGHT_PCT_TOLERANCE = 0.01        # Accounts for 2-decimal rounding of primary_weight_pct_* in Phase 5
CONTRIBUTION_SUM_TOLERANCE = 0.02  # Accounts for 2-decimal rounding of evi_primary_score in Phase 5


def load_country_analysis_data(project_root: Path) -> Dict[str, pd.DataFrame]:
    """Load all required Phase 3 and Phase 5 CSV outputs (read-only)."""
    processed = project_root / "data" / "processed"
    files = {
        "evi": processed / "evi_scores.csv",
        "sens": processed / "evi_sensitivity.csv",
        "latest_long": processed / "latest_observations_long.csv",
        "obs_long": processed / "observations_long.csv",
        "registry": processed / "indicator_registry.csv",
        "dq_cov": processed / "dq_country_coverage.csv",
        "dq_matrix": processed / "dq_country_indicator_matrix.csv",
        "unmapped": processed / "unmapped_african_observations.csv",
    }
    data: Dict[str, pd.DataFrame] = {}
    for key, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Required processed dataset not found: {path}")
        data[key] = pd.read_csv(path)
    return data


def classify_indicator_metadata(registry_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify indicators from indicator_registry.csv into explicit governance tiers:
      1. Quarantined from Analytical Use (pre_primary_age_UNVERIFIED)
      2. Verified Definition & Unit (unit_verified == True)
      3. Eligible for Primary EVI (Provisional Unit)
      4. Provisional Unit (Contextual / Sensitivity Only)
    """
    reg = registry_df.copy()

    def _is_verified_bool(val: Any) -> bool:
        if pd.isna(val):
            return False
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in {"true", "1", "yes", "verified"}

    def _classify_row(row: pd.Series) -> Tuple[str, str]:
        ind_id = str(row["indicator_id"])
        verified = _is_verified_bool(row.get("unit_verified", False))

        if ind_id == QUARANTINED_INDICATOR_ID or "UNVERIFIED" in ind_id:
            return (
                "Quarantined from Analytical Use",
                "Unverified unit/definition; excluded from EVI, summaries, and standard historical plots",
            )
        if verified:
            return (
                "Verified Definition & Unit",
                "Definition and unit verified in registry",
            )
        if ind_id in PRIMARY_EVI_INDICATOR_IDS:
            return (
                "Eligible for Primary EVI (Provisional Unit)",
                "Included in Primary Provisional EVI; unit status remains PROVISIONAL in registry",
            )
        return (
            "Provisional Unit (Contextual / Sensitivity Only)",
            "Excluded from Primary EVI (raw count or provisional share); contextual/sensitivity use only",
        )

    classified = reg.apply(_classify_row, axis=1)
    reg["verification_tier"] = [c[0] for c in classified]
    reg["analytical_eligibility_note"] = [c[1] for c in classified]
    return reg


def compute_dimension_contributions(c_row: pd.Series) -> Dict[str, Any]:
    """
    Independently reproduce Phase 5 EVI dimension weights using the exact PRIMARY_RAW_WEIGHTS
    from src.vulnerability renormalised over the country's available non-null dimensions.
    Explicitly verifies:
      1. Calculated renormalised weights (%) vs exported primary_weight_pct_* columns within WEIGHT_PCT_TOLERANCE.
      2. Reconstructed EVI score vs exported evi_primary_score within CONTRIBUTION_SUM_TOLERANCE.
    """
    raw_learn = float(PRIMARY_RAW_WEIGHTS["learning_vulnerability"])
    raw_gender = float(PRIMARY_RAW_WEIGHTS["gender_inequality_score"])

    learn_val = c_row.get("learning_vulnerability")
    gender_val = c_row.get("gender_inequality_score")
    evi_score = c_row.get("evi_primary_score")

    exported_w_learn_pct = c_row.get("primary_weight_pct_learning_vulnerability")
    exported_w_gender_pct = c_row.get("primary_weight_pct_gender_inequality_score")

    has_learn = pd.notna(learn_val)
    has_gender = pd.notna(gender_val)
    n_avail = int(has_learn) + int(has_gender)

    if n_avail == 0 or pd.isna(evi_score):
        return {
            "coverage_type": "insufficient",
            "is_complete": False,
            "is_partial": False,
            "raw_weight_learning": raw_learn,
            "raw_weight_gender": raw_gender,
            "learning_exact_weight": np.nan,
            "gender_exact_weight": np.nan,
            "calc_weight_pct_learning": np.nan,
            "calc_weight_pct_gender": np.nan,
            "exported_weight_pct_learning": float(exported_w_learn_pct) if pd.notna(exported_w_learn_pct) else np.nan,
            "exported_weight_pct_gender": float(exported_w_gender_pct) if pd.notna(exported_w_gender_pct) else np.nan,
            "weights_match_exported": None,
            "learning_contribution_pts": np.nan,
            "gender_contribution_pts": np.nan,
            "reconstructed_score": np.nan,
            "exported_evi_score": np.nan,
            "score_diff": np.nan,
            "sum_verified_within_tolerance": None,
            "dominant_dimension": None,
            "comparability_note": "Insufficient Data (0/2 dimensions): no primary EVI dimensions available; score is intentionally NaN.",
        }

    eff_learn = raw_learn if has_learn else 0.0
    eff_gender = raw_gender if has_gender else 0.0
    total_eff = eff_learn + eff_gender

    w_learn = eff_learn / total_eff
    w_gender = eff_gender / total_eff

    calc_w_learn_pct = round(w_learn * 100.0, 2)
    calc_w_gender_pct = round(w_gender * 100.0, 2)

    exp_l = float(exported_w_learn_pct) if pd.notna(exported_w_learn_pct) else np.nan
    exp_g = float(exported_w_gender_pct) if pd.notna(exported_w_gender_pct) else np.nan

    weights_match = bool(
        (
            not has_learn
            or (
                pd.notna(exp_l)
                and abs(calc_w_learn_pct - exp_l) <= WEIGHT_PCT_TOLERANCE
            )
        )
        and (
            not has_gender
            or (
                pd.notna(exp_g)
                and abs(calc_w_gender_pct - exp_g) <= WEIGHT_PCT_TOLERANCE
            )
        )
        and (
            has_learn
            or pd.isna(exp_l)
            or abs(exp_l) <= WEIGHT_PCT_TOLERANCE
        )
        and (
            has_gender
            or pd.isna(exp_g)
            or abs(exp_g) <= WEIGHT_PCT_TOLERANCE
        )
    )

    contrib_learn = float(learn_val) * w_learn if has_learn else np.nan
    contrib_gender = float(gender_val) * w_gender if has_gender else np.nan

    reconstructed = (
        (contrib_learn if has_learn else 0.0)
        + (contrib_gender if has_gender else 0.0)
    )
    exported_score_f = float(evi_score)
    score_diff = abs(reconstructed - exported_score_f)
    score_matches = bool(score_diff <= CONTRIBUTION_SUM_TOLERANCE)

    if n_avail == 2:
        if np.isclose(contrib_learn, contrib_gender, atol=1e-6):
            dominant = "Equal contribution from Learning Vulnerability and Gender Inequality"
        elif contrib_learn > contrib_gender:
            dominant = "Learning Vulnerability (Inverted LAYS)"
        else:
            dominant = "Gender Inequality (Same-Year Enrolment Pairs)"

        return {
            "coverage_type": "complete_2of2",
            "is_complete": True,
            "is_partial": False,
            "raw_weight_learning": raw_learn,
            "raw_weight_gender": raw_gender,
            "learning_exact_weight": w_learn,
            "gender_exact_weight": w_gender,
            "calc_weight_pct_learning": calc_w_learn_pct,
            "calc_weight_pct_gender": calc_w_gender_pct,
            "exported_weight_pct_learning": exp_l,
            "exported_weight_pct_gender": exp_g,
            "weights_match_exported": weights_match,
            "learning_contribution_pts": round(contrib_learn, 4),
            "gender_contribution_pts": round(contrib_gender, 4),
            "reconstructed_score": round(reconstructed, 4),
            "exported_evi_score": exported_score_f,
            "score_diff": round(score_diff, 6),
            "sum_verified_within_tolerance": score_matches,
            "dominant_dimension": dominant,
            "comparability_note": (
                "Complete 2/2 coverage: exact Phase 5 raw weights (0.25 Learning, 0.20 Gender) "
                "renormalised to 25/45 (55.56%) and 20/45 (44.44%)."
            ),
        }

    single_dim_name = (
        "Learning Vulnerability (Inverted LAYS)"
        if has_learn
        else "Gender Inequality (Same-Year Enrolment Pairs)"
    )
    return {
        "coverage_type": "partial_1of2",
        "is_complete": False,
        "is_partial": True,
        "raw_weight_learning": raw_learn,
        "raw_weight_gender": raw_gender,
        "learning_exact_weight": w_learn,
        "gender_exact_weight": w_gender,
        "calc_weight_pct_learning": calc_w_learn_pct,
        "calc_weight_pct_gender": calc_w_gender_pct,
        "exported_weight_pct_learning": exp_l,
        "exported_weight_pct_gender": exp_g,
        "weights_match_exported": weights_match,
        "learning_contribution_pts": round(contrib_learn, 4) if has_learn else np.nan,
        "gender_contribution_pts": round(contrib_gender, 4) if has_gender else np.nan,
        "reconstructed_score": round(reconstructed, 4),
        "exported_evi_score": exported_score_f,
        "score_diff": round(score_diff, 6),
        "sum_verified_within_tolerance": score_matches,
        "dominant_dimension": None,
        "comparability_note": (
            f"Partial 1/2 coverage: based solely on {single_dim_name} (100.00% renormalised weight). "
            "Not directly comparable to a Complete 2/2 EVI score."
        ),
    }


def compute_subregion_context(evi_df: pd.DataFrame, c_row: pd.Series) -> Dict[str, Any]:
    """
    Build a coverage-separated subregional comparison:
      - Separates Complete (2/2), Partial (1/2), and Insufficient (0/2) features.
      - Never ranks or averages Partial 1/2 countries together with Complete 2/2 countries.
      - Computes a subregional rank within the matching coverage cohort ONLY when
        at least MIN_SUBREGION_COMPARABLE_PEERS (3) countries exist in that cohort.
    """
    subregion = c_row["subregion"]
    iso3 = c_row["iso3"]
    target_dims = int(c_row["primary_dimensions_available"])

    sub_all = evi_df[evi_df["subregion"] == subregion].copy()
    sub_2of2 = sub_all[
        (sub_all["primary_dimensions_available"] == 2) & (sub_all["evi_primary_score"].notna())
    ].copy()
    sub_1of2 = sub_all[
        (sub_all["primary_dimensions_available"] == 1) & (sub_all["evi_primary_score"].notna())
    ].copy()
    sub_0of2 = sub_all[sub_all["primary_dimensions_available"] == 0].copy()

    def _cohort_stats(df_cohort: pd.DataFrame) -> Dict[str, Any]:
        n = int(len(df_cohort))
        if n == 0:
            return {
                "count": 0,
                "median_score": np.nan,
                "min_score": np.nan,
                "max_score": np.nan,
                "year_min": np.nan,
                "year_max": np.nan,
                "mixed_year_count": 0,
            }
        return {
            "count": n,
            "median_score": round(float(df_cohort["evi_primary_score"].median()), 2),
            "min_score": round(float(df_cohort["evi_primary_score"].min()), 2),
            "max_score": round(float(df_cohort["evi_primary_score"].max()), 2),
            "year_min": int(df_cohort["evi_year_min"].min()) if df_cohort["evi_year_min"].notna().any() else np.nan,
            "year_max": int(df_cohort["evi_year_max"].max()) if df_cohort["evi_year_max"].notna().any() else np.nan,
            "mixed_year_count": int(
                df_cohort["temporal_compatibility"].astype(str).str.startswith("Mixed-Year").sum()
            ),
        }

    stats_2of2 = _cohort_stats(sub_2of2)
    stats_1of2 = _cohort_stats(sub_1of2)

    cohort_rank = None
    cohort_size = 0
    rank_note = ""

    if target_dims == 0 or pd.isna(c_row["evi_primary_score"]):
        rank_note = "Country has Insufficient Data (0/2 dimensions); no subregional rank computed."
    else:
        cohort_df = sub_2of2 if target_dims == 2 else sub_1of2
        cohort_label = "Complete 2/2" if target_dims == 2 else "Partial 1/2"
        cohort_size = int(len(cohort_df))
        if cohort_size < MIN_SUBREGION_COMPARABLE_PEERS:
            rank_note = (
                f"Subregional rank omitted: only {cohort_size} {cohort_label} peer(s) in {subregion} "
                f"(minimum {MIN_SUBREGION_COMPARABLE_PEERS} comparable peers required)."
            )
        else:
            ranked = cohort_df["evi_primary_score"].rank(ascending=False, method="min")
            cohort_rank = int(ranked.loc[cohort_df["iso3"] == iso3].iloc[0])
            rank_note = (
                f"Ranked #{cohort_rank} of {cohort_size} {cohort_label} countries in {subregion} "
                f"(1 = highest vulnerability; evaluated strictly within {cohort_label} cohort)."
            )

    return {
        "subregion": subregion,
        "total_features_in_subregion": int(len(sub_all)),
        "complete_2of2_stats": stats_2of2,
        "partial_1of2_stats": stats_1of2,
        "insufficient_0of2_count": int(len(sub_0of2)),
        "comparable_cohort_size": cohort_size,
        "comparable_cohort_rank": cohort_rank,
        "rank_note": rank_note,
        "complete_2of2_peers_df": sub_2of2[
            [
                "iso3",
                "country",
                "evi_primary_score",
                "evi_category",
                "evi_year_min",
                "evi_year_max",
                "temporal_compatibility",
            ]
        ].sort_values(by=["evi_primary_score", "iso3"], ascending=[False, True]),
        "partial_1of2_peers_df": sub_1of2[
            [
                "iso3",
                "country",
                "evi_primary_score",
                "evi_category",
                "learning_vulnerability",
                "gender_inequality_score",
                "evi_year_min",
                "evi_year_max",
                "temporal_compatibility",
            ]
        ].sort_values(by=["evi_primary_score", "iso3"], ascending=[False, True]),
        "insufficient_0of2_peers_df": sub_0of2[
            ["iso3", "country", "feature_type", "evi_category"]
        ].sort_values(by=["iso3"]),
    }


def summarize_country_evidence(
    c_row: pd.Series,
    contributions: Dict[str, Any],
    missing_indicators: List[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Threshold-free, evidence-based descriptive synthesis of observed country indicators.
    Reports actual values, years, signed gender parity directions, provisional indicators,
    contextual out-of-school counts, and non-causal candidate focus areas.
    """
    n_dims = int(c_row["primary_dimensions_available"])
    observations: List[Dict[str, str]] = []
    candidate_focus_areas: List[Dict[str, str]] = []

    if n_dims == 0 or pd.isna(c_row["evi_primary_score"]):
        return {
            "has_evi": False,
            "observations": [
                {
                    "domain": "Data Availability",
                    "finding": (
                        f"{c_row['country']} ({c_row['feature_type']}) has no valid observations in "
                        "either primary EVI dimension (Learning or Gender). No vulnerability challenges "
                        "can be inferred."
                    ),
                }
            ],
            "candidate_focus_areas": [],
            "unmeasured_notice": (
                "Retention rates, school infrastructure, out-of-school rates, and primary EVI indicators "
                "are unavailable for this feature."
            ),
        }

    # 1. Primary EVI & Dimension Driver Summary
    if contributions["coverage_type"] == "complete_2of2":
        observations.append(
            {
                "domain": "Primary Provisional EVI Driver",
                "finding": (
                    f"Provisional EVI is {float(c_row['evi_primary_score']):.2f}/100 ({c_row['evi_category']}), "
                    f"composed of {contributions['learning_contribution_pts']:.2f} pts from Learning Vulnerability "
                    f"(exact weight 25/45 = {contributions['calc_weight_pct_learning']:.2f}%) and "
                    f"{contributions['gender_contribution_pts']:.2f} pts from Gender Inequality "
                    f"(exact weight 20/45 = {contributions['calc_weight_pct_gender']:.2f}%). "
                    f"Larger contributing dimension: {contributions['dominant_dimension']}."
                ),
            }
        )
    else:
        observations.append(
            {
                "domain": "Partial Coverage EVI Basis",
                "finding": contributions["comparability_note"],
            }
        )

    # 2. Learning Dimension (LAYS)
    if pd.notna(c_row["lays"]):
        yr = int(float(c_row["lays_year"]))
        observations.append(
            {
                "domain": "Learning Outcomes (LAYS)",
                "finding": (
                    f"Observed Learning-Adjusted Years of Schooling is {float(c_row['lays']):.2f} years "
                    f"(observed in {yr}), corresponding to a normalised Learning Vulnerability score of "
                    f"{float(c_row['learning_vulnerability']):.2f}/100."
                ),
            }
        )
        candidate_focus_areas.append(
            {
                "focus_area": "Foundational Learning Quality & Instructional Support",
                "supporting_evidence": f"LAYS = {float(c_row['lays']):.2f} yrs ({yr}); Learning Vulnerability = {float(c_row['learning_vulnerability']):.2f}/100.",
                "pre_implementation_check": "Verify national learning assessments, curriculum pacing, and teacher training needs before designing programmes.",
            }
        )

    # 3. Gender Parity Dimension (Same-Year Matched Pairs)
    level_specs = [
        ("Primary Net Enrolment", "gender_primary_abs_gap", "gender_primary_signed_gap", "gender_primary_matched_year"),
        ("Secondary Net Enrolment", "gender_secondary_abs_gap", "gender_secondary_signed_gap", "gender_secondary_matched_year"),
        ("Tertiary Gross Enrolment", "gender_tertiary_abs_gap", "gender_tertiary_signed_gap", "gender_tertiary_matched_year"),
    ]
    matched_level_notes: List[str] = []
    for label, abs_col, sign_col, yr_col in level_specs:
        if pd.notna(c_row.get(abs_col)):
            abs_g = float(c_row[abs_col])
            sign_g = float(c_row[sign_col])
            yr = int(float(c_row[yr_col]))
            if np.isclose(abs_g, 0.0, atol=1e-6):
                direction = "exact female-male parity (0.00 pts gap)"
            elif sign_g > 0:
                direction = f"female enrolment lower than male by {abs_g:.2f} percentage points (M - F = {sign_g:+.2f})"
            else:
                direction = f"male enrolment lower than female by {abs_g:.2f} percentage points (M - F = {sign_g:+.2f})"
            matched_level_notes.append(f"{label} ({yr}): {direction}")

    if matched_level_notes:
        observations.append(
            {
                "domain": "Same-Year Gender Enrolment Parity",
                "finding": (
                    f"Composite Gender Inequality score is {float(c_row['gender_inequality_score']):.2f}/100 "
                    f"across {int(c_row['gender_levels_available'])}/3 matched levels. "
                    + " | ".join(matched_level_notes)
                ),
            }
        )
        candidate_focus_areas.append(
            {
                "focus_area": "Level-Targeted Gender Enrolment & Parity Support",
                "supporting_evidence": "; ".join(matched_level_notes),
                "pre_implementation_check": "Confirm whether observed disparity reflects female or male exclusion at the specific school level and inspect sub-national barriers.",
            }
        )

    # 4. Provisional Basic Education Indicator
    if pd.notna(c_row.get("no_formal_education_share_provisional")):
        nfe_val = float(c_row["no_formal_education_share_provisional"])
        nfe_yr = int(float(c_row["no_formal_education_share_year"]))
        observations.append(
            {
                "domain": "Basic Education Share (Provisional Indicator)",
                "finding": (
                    f"Reported share with no formal education is {nfe_val:.2f}% ({nfe_yr}). "
                    "Unit and definition carry PROVISIONAL status in the registry; excluded from Primary EVI."
                ),
            }
        )
        candidate_focus_areas.append(
            {
                "focus_area": "Adult & Youth Foundational Access Diagnostics (Provisional)",
                "supporting_evidence": f"Provisional no_formal_education_share = {nfe_val:.2f}% ({nfe_yr}).",
                "pre_implementation_check": "Verify age cohort definition and survey source before committing resources.",
            }
        )

    # 5. Contextual Out-of-School Volume (Strictly Raw Count, Not Rate)
    if pd.notna(c_row.get("oos_children_total_context_count")):
        oos_cnt = int(round(float(c_row["oos_children_total_context_count"])))
        oos_yr = int(float(c_row["oos_children_total_year"]))
        observations.append(
            {
                "domain": "Out-of-School Children (Contextual Count Only)",
                "finding": (
                    f"Observed out-of-school count is {oos_cnt:,} children ({oos_yr}). "
                    "This is a raw headcount, NOT a population-adjusted rate, and is excluded from EVI scoring."
                ),
            }
        )
        candidate_focus_areas.append(
            {
                "focus_area": "Out-of-School Re-Enrolment & Access Capacity Planning (Contextual)",
                "supporting_evidence": f"Contextual raw count: {oos_cnt:,} out-of-school children ({oos_yr}); no rate denominator supplied.",
                "pre_implementation_check": "Pair headcounts with school-age population denominators and regional administrative records to estimate local rates.",
            }
        )

    unmeasured_parts = [
        "Retention vulnerability and school infrastructure indicators were not supplied in the project datasets."
    ]
    if missing_indicators:
        missing_names = [m["indicator_id"] for m in missing_indicators]
        unmeasured_parts.append(
            f"Country-specific missing non-quarantined indicators ({len(missing_names)}): {', '.join(missing_names)}."
        )

    return {
        "has_evi": True,
        "observations": observations,
        "candidate_focus_areas": candidate_focus_areas,
        "unmeasured_notice": " ".join(unmeasured_parts),
    }


def build_country_profile(iso3: str, data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Assemble the complete analytical profile for a single GeoJSON country/feature."""
    evi_df = data["evi"]
    sens_df = data["sens"]
    latest_long = data["latest_long"]
    dq_cov = data["dq_cov"]
    dq_matrix = data["dq_matrix"]
    registry = classify_indicator_metadata(data["registry"])

    matches = evi_df[evi_df["iso3"] == iso3]
    if matches.empty:
        raise ValueError(f"ISO3 code '{iso3}' not found in evi_scores.csv")
    c_row = matches.iloc[0]

    sens_match = sens_df[sens_df["iso3"] == iso3]
    s_row = sens_match.iloc[0] if not sens_match.empty else None

    cov_match = dq_cov[dq_cov["iso3"] == iso3]
    cov_row = cov_match.iloc[0] if not cov_match.empty else None

    # Parse missing non-quarantined indicators from dq_country_indicator_matrix.csv
    missing_indicators: List[Dict[str, str]] = []
    mat_match = dq_matrix[dq_matrix["iso3"] == iso3]
    if not mat_match.empty:
        m_row = mat_match.iloc[0]
        skip_cols = {"iso3", "country", "feature_type", "n_indicators_missing", QUARANTINED_INDICATOR_ID}
        for col in dq_matrix.columns:
            if col in skip_cols:
                continue
            val = m_row[col]
            val_str = "" if pd.isna(val) else str(val).strip()
            if pd.isna(val) or val_str.upper().startswith("MISSING"):
                missing_indicators.append(
                    {
                        "indicator_id": col,
                        "matrix_status": val_str if val_str else "MISSING",
                    }
                )

    # Latest indicator table joined with registry verification tiers
    country_latest = latest_long[latest_long["iso3"] == iso3].copy()
    merged_ind = registry.merge(
        country_latest[["indicator_id", "year", "value", "status", "derived", "is_zero_value", "review_flag"]],
        on="indicator_id",
        how="left",
        suffixes=("_registry", "_observation"),
    )
    merged_ind = merged_ind.rename(
        columns={
            "status_registry": "registry_status",
            "status_observation": "status",
        }
    )

    quarantined_df = merged_ind[merged_ind["indicator_id"] == QUARANTINED_INDICATOR_ID].copy()
    non_quarantined_df = merged_ind[merged_ind["indicator_id"] != QUARANTINED_INDICATOR_ID].copy()

    contributions = compute_dimension_contributions(c_row)
    subregion_ctx = compute_subregion_context(evi_df, c_row)
    evidence_summary = summarize_country_evidence(c_row, contributions, missing_indicators)

    return {
        "iso3": iso3,
        "country": str(c_row["country"]),
        "subregion": str(c_row["subregion"]),
        "feature_type": str(c_row["feature_type"]),
        "evi_row": c_row,
        "sensitivity_row": s_row,
        "coverage_row": cov_row,
        "contributions": contributions,
        "subregion_context": subregion_ctx,
        "evidence_summary": evidence_summary,
        "indicators_table": non_quarantined_df,
        "quarantined_table": quarantined_df,
        "missing_indicators": missing_indicators,
    }


def get_country_historical_series(
    iso3: str,
    indicator_id: str,
    obs_long_df: pd.DataFrame,
    registry_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Extract exact historical observations from observations_long.csv for (iso3, indicator_id).
    Never interpolates, resamples, or zero-fills missing years.
    Blocks quarantined indicators from verified historical analysis.
    """
    if indicator_id == QUARANTINED_INDICATOR_ID or "UNVERIFIED" in indicator_id:
        raise ValueError(
            f"Indicator '{indicator_id}' is quarantined and excluded from verified historical analysis."
        )

    sub = obs_long_df[
        (obs_long_df["iso3"] == iso3) & (obs_long_df["indicator_id"] == indicator_id)
    ].copy()
    sub["year"] = pd.to_numeric(sub["year"], errors="coerce")
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.dropna(subset=["year", "value"]).sort_values(by="year", ascending=True).reset_index(drop=True)

    reg_match = registry_df[registry_df["indicator_id"] == indicator_id]
    label = str(reg_match.iloc[0]["label"]) if not reg_match.empty else indicator_id
    unit = str(reg_match.iloc[0]["unit"]) if not reg_match.empty else ""
    unit_status = str(reg_match.iloc[0]["unit_status"]) if not reg_match.empty else "PROVISIONAL"

    n_obs = int(len(sub))
    if n_obs == 0:
        return {
            "iso3": iso3,
            "indicator_id": indicator_id,
            "label": label,
            "unit": unit,
            "unit_status": unit_status,
            "observations_df": sub,
            "n_obs": 0,
            "year_min": None,
            "year_max": None,
            "max_consecutive_gap_years": None,
            "supplied_count": 0,
            "derived_count": 0,
            "series_interpretation_flag": "No observations recorded for this indicator.",
        }

    years = sub["year"].astype(int).tolist()
    year_min = min(years)
    year_max = max(years)
    gaps = [years[i + 1] - years[i] for i in range(len(years) - 1)]
    max_gap = max(gaps) if gaps else 0

    supplied_count = int((sub["status"].astype(str).str.lower() == "supplied").sum())
    derived_count = int((sub["status"].astype(str).str.lower() == "derived").sum())

    if n_obs == 1:
        flag = (
            f"Single-year snapshot only ({year_min}). One observation cannot establish a historical trend."
        )
    elif max_gap > 5 or n_obs < 3:
        flag = (
            f"Irregular / sparse multi-year points ({n_obs} observations spanning {year_min}–{year_max}; "
            f"max gap = {max_gap} yrs). Do not infer a continuous trend across unobserved years."
        )
    else:
        flag = (
            f"Multi-year observations ({n_obs} points spanning {year_min}–{year_max}; "
            f"max gap = {max_gap} yrs). Individual observed points are shown without interpolation."
        )

    return {
        "iso3": iso3,
        "indicator_id": indicator_id,
        "label": label,
        "unit": unit,
        "unit_status": unit_status,
        "observations_df": sub,
        "n_obs": n_obs,
        "year_min": year_min,
        "year_max": year_max,
        "max_consecutive_gap_years": max_gap,
        "supplied_count": supplied_count,
        "derived_count": derived_count,
        "series_interpretation_flag": flag,
    }


def get_unmapped_country_profile(
    iso3: str, unmapped_df: pd.DataFrame, registry_df: pd.DataFrame
) -> Dict[str, Any]:
    """Summarize observations for unmapped island states (MUS, SYC) that lack GeoJSON polygons."""
    sub = unmapped_df[unmapped_df["iso3"] == iso3].copy()
    if sub.empty:
        raise ValueError(f"Unmapped ISO3 '{iso3}' not found in unmapped_african_observations.csv")

    country_name = str(sub.iloc[0]["country"])
    sub["year"] = pd.to_numeric(sub["year"], errors="coerce")
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")

    summary_rows: List[Dict[str, Any]] = []
    for ind_id, grp in sub.groupby("indicator_id", sort=True):
        valid_grp = grp.dropna(subset=["year", "value"]).sort_values("year")
        latest_row = valid_grp.iloc[-1] if not valid_grp.empty else None
        reg_m = registry_df[registry_df["indicator_id"] == ind_id]
        label = str(reg_m.iloc[0]["label"]) if not reg_m.empty else str(ind_id)
        is_quarantined = str(ind_id) == QUARANTINED_INDICATOR_ID or "UNVERIFIED" in str(ind_id)
        summary_rows.append(
            {
                "indicator_id": ind_id,
                "label": label,
                "observations": int(len(valid_grp)),
                "year_min": int(valid_grp["year"].min()) if not valid_grp.empty else np.nan,
                "year_max": int(valid_grp["year"].max()) if not valid_grp.empty else np.nan,
                "latest_value": float(latest_row["value"]) if latest_row is not None else np.nan,
                "latest_year": int(latest_row["year"]) if latest_row is not None else np.nan,
                "unit": str(latest_row["unit"]) if latest_row is not None else "",
                "status": str(latest_row["status"]) if latest_row is not None else "",
                "analytical_status": "Quarantined (Unverified)" if is_quarantined else "Provisional Unit",
            }
        )

    return {
        "iso3": iso3,
        "country": country_name,
        "total_observations": int(len(sub)),
        "indicator_summary_df": pd.DataFrame(summary_rows),
        "raw_observations_df": sub.sort_values(["indicator_id", "year"]).reset_index(drop=True),
        "limitation_note": (
            f"{country_name} ({iso3}) has no boundary polygon in custom_geo.json and is excluded "
            "from the mapped GeoJSON EVI table. Observations are preserved from raw source files."
        ),
    }