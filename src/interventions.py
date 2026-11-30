"""
EduRescue - Phase 8: Deterministic, Evidence-Linked Intervention Recommendation Engine
Distinguishes clearly between:
  1. Observed evidence signals (exact values, years, parity direction, EVI composition context)
  2. Candidate interventions requiring local validation (triggered only when an EVI-eligible
     indicator exceeds a temporally comparable leave-one-out peer median)
  3. Assessment / investigation options & contextual indicators (non-elevated gaps, temporally
     limited observations, raw OOS counts, provisional sensitivity proxies, and unmeasured
     teacher/infrastructure dimensions)

Never uses dominant-dimension status as an intervention trigger, never includes the target
country in its own peer median, never compares temporally incomparable periods as contemporaneous,
never fabricates effectiveness percentages, budgets, beneficiary counts, or causal claims,
and never treats missing data as zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from src.country_analysis import (
    QUARANTINED_INDICATOR_ID,
    build_country_profile,
    load_country_analysis_data,
)


INSUFFICIENT_EVIDENCE_MESSAGE = "Insufficient evidence to generate a country-specific recommendation."
CANDIDATE_DISCLAIMER = (
    "Candidate intervention for consideration only — not a proven intervention or guaranteed result."
)
TEMPORAL_WINDOW_YEARS = 5
MIN_CONTEMPORANEOUS_PEERS = 5

UNMEASURED_CONDITIONAL_OPTIONS: List[Dict[str, str]] = [
    {
        "intervention_category": "Teacher Support and Instructional Quality",
        "status": "Conditional Assessment Option (No Direct Teacher Data Supplied)",
        "reason": (
            "No teacher headcount, qualification, pupil-teacher ratio, or classroom observation datasets "
            "were supplied. Do not infer a teacher shortage without national EMIS verification."
        ),
    },
    {
        "intervention_category": "Education Infrastructure and Learning Environment Improvements",
        "status": "Conditional Assessment Option (No Direct Infrastructure Data Supplied)",
        "reason": (
            "No school facility, classroom, WASH, electricity, or textbook inventory datasets were supplied. "
            "Infrastructure needs must be established via local facility audits before allocation."
        ),
    },
]


def _fmt_year(val: Any) -> Optional[int]:
    """Convert a numeric year value to int safely, returning None when missing."""
    if pd.isna(val):
        return None
    return int(float(val))


def resolve_map_click_selection(
    selection_event: Any,
    valid_isos: Set[str],
    scored_isos: Optional[Set[str]] = None,
    filtered_isos: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Safely extract and validate an ISO3 country code from a Streamlit Plotly choropleth
    click/selection event (`st.plotly_chart(..., on_select='rerun', selection_mode='points')`).

    Handles both Streamlit PlotlyState objects and plain dictionaries.
    Distinguishes active scored countries from Insufficient Data (NaN EVI) and Filtered-Out
    polygons so clicking grey polygons never triggers false recommendations.
    """
    if selection_event is None:
        return {"has_selection": False, "iso3": None, "status": "none", "message": ""}

    selection_obj = getattr(selection_event, "selection", None)
    if selection_obj is None and isinstance(selection_event, dict):
        selection_obj = selection_event.get("selection")

    if selection_obj is None:
        return {"has_selection": False, "iso3": None, "status": "none", "message": ""}

    points = getattr(selection_obj, "points", None)
    if points is None and isinstance(selection_obj, dict):
        points = selection_obj.get("points", [])

    if not points:
        return {"has_selection": False, "iso3": None, "status": "none", "message": ""}

    first_pt = points[0]
    raw_loc = None
    if isinstance(first_pt, dict):
        raw_loc = first_pt.get("location")
        if raw_loc is None and isinstance(first_pt.get("customdata"), (list, tuple)) and first_pt["customdata"]:
            raw_loc = first_pt["customdata"][0]
    else:
        raw_loc = getattr(first_pt, "location", None)

    if raw_loc is None:
        return {
            "has_selection": False,
            "iso3": None,
            "status": "invalid",
            "message": "Clicked map point did not carry an ISO3 location identifier.",
        }

    iso3 = str(raw_loc).strip().upper()
    if iso3 not in valid_isos:
        return {
            "has_selection": False,
            "iso3": None,
            "status": "invalid",
            "message": f"Clicked code '{iso3}' is not in the validated 54-feature GeoJSON list.",
        }

    if filtered_isos is not None and iso3 not in filtered_isos:
        return {
            "has_selection": True,
            "iso3": iso3,
            "status": "filtered_out",
            "message": (
                f"{iso3} is currently excluded by active sidebar filters. "
                "No recommendations are generated for filtered-out map selections."
            ),
        }

    if scored_isos is not None and iso3 not in scored_isos:
        return {
            "has_selection": True,
            "iso3": iso3,
            "status": "insufficient_data",
            "message": f"{iso3} has Insufficient Data (0/2 EVI dimensions). {INSUFFICIENT_EVIDENCE_MESSAGE}",
        }

    return {
        "has_selection": True,
        "iso3": iso3,
        "status": "valid_scored",
        "message": f"Selected {iso3} from map click.",
    }


def _evaluate_temporal_median(
    evi_df: pd.DataFrame,
    value_col: str,
    year_col: str,
    target_year: Optional[int],
    target_iso3: str,
) -> Dict[str, Any]:
    """
    Evaluate whether a temporally defensible leave-one-out cross-country peer median exists
    for a given indicator, target observation year, and target country:
      - Excludes `target_iso3` from the peer pool to prevent self-inclusion bias.
      - Inspects actual observation years across all other valid countries in evi_df.
      - Restricts peer comparison to OTHER countries observed within +/- TEMPORAL_WINDOW_YEARS
        (5 yrs) of `target_year` and requires at least MIN_CONTEMPORANEOUS_PEERS (5) other
        countries in that window.
      - Calculates the median strictly from those qualifying other countries.
      - If fewer than 5 other countries qualify (or target_year is missing), classifies the
        cross-country comparison as 'temporally_limited' so it cannot trigger a programme.
    """
    peers_only = evi_df[evi_df["iso3"].astype(str).str.upper() != target_iso3.strip().upper()].copy()
    vals = pd.to_numeric(peers_only[value_col], errors="coerce")
    yrs = pd.to_numeric(peers_only[year_col], errors="coerce")
    valid_peers = pd.DataFrame({"val": vals, "yr": yrs}).dropna()

    if valid_peers.empty or target_year is None:
        return {
            "temporally_comparable": False,
            "comparability_status": "Temporally limited (no valid other-country peer years available)",
            "cohort_median": np.nan,
            "cohort_count": 0,
            "cohort_year_min": None,
            "cohort_year_max": None,
            "dataset_year_min": None,
            "dataset_year_max": None,
            "dataset_year_span": None,
        }

    ds_min = int(valid_peers["yr"].min())
    ds_max = int(valid_peers["yr"].max())
    ds_span = ds_max - ds_min

    cohort = valid_peers[(valid_peers["yr"] - target_year).abs() <= TEMPORAL_WINDOW_YEARS]
    cohort_count = int(len(cohort))

    if cohort_count < MIN_CONTEMPORANEOUS_PEERS:
        return {
            "temporally_comparable": False,
            "comparability_status": (
                f"Temporally limited: only {cohort_count} other peer country(ies) observed within "
                f"±{TEMPORAL_WINDOW_YEARS} yrs of {target_year} (minimum {MIN_CONTEMPORANEOUS_PEERS} other "
                f"countries required; peer dataset spans {ds_min}–{ds_max})"
            ),
            "cohort_median": np.nan,
            "cohort_count": cohort_count,
            "cohort_year_min": int(cohort["yr"].min()) if cohort_count > 0 else None,
            "cohort_year_max": int(cohort["yr"].max()) if cohort_count > 0 else None,
            "dataset_year_min": ds_min,
            "dataset_year_max": ds_max,
            "dataset_year_span": ds_span,
        }

    c_min = int(cohort["yr"].min())
    c_max = int(cohort["yr"].max())
    cohort_median = float(cohort["val"].median())

    if ds_span == 0:
        status_txt = (
            f"Contemporaneous peer sample ({cohort_count} other countries, all observed in {ds_min}; "
            f"peer median = {cohort_median:.2f})"
        )
    else:
        status_txt = (
            f"Contemporaneous peer window ({cohort_count} other countries within ±{TEMPORAL_WINDOW_YEARS} yrs "
            f"of {target_year} [{c_min}–{c_max}], peer median = {cohort_median:.2f}; note: full peer dataset "
            f"spans {ds_min}–{ds_max})"
        )

    return {
        "temporally_comparable": True,
        "comparability_status": status_txt,
        "cohort_median": cohort_median,
        "cohort_count": cohort_count,
        "cohort_year_min": c_min,
        "cohort_year_max": c_max,
        "dataset_year_min": ds_min,
        "dataset_year_max": ds_max,
        "dataset_year_span": ds_span,
    }


def generate_country_recommendations(
    iso3: str,
    data: Dict[str, pd.DataFrame],
    is_filtered_out: bool = False,
) -> Dict[str, Any]:
    """
    Generate deterministic, evidence-linked outputs for a single country using its Phase 7
    profile and Phase 5 EVI outputs.

    Methodological Rules:
      - Dominant EVI dimension is reported strictly as descriptive composition context,
        NEVER as an independent trigger for a candidate programme.
      - Cross-country peer median comparisons exclude the target country (leave-one-out) and
        require >= 5 other countries within +/- 5 years of the target country's observation year.
        Temporally limited observations cannot trigger programme recommendations and are routed
        to local assessment options instead.
      - Raw out-of-school counts and provisional sensitivity proxies (`no_formal_education_share`)
        never trigger standalone programme recommendations without denominators/verification.
      - Insufficient Data (0/2 dimensions) and filtered-out countries receive zero recommendations.
    """
    profile = build_country_profile(iso3, data)
    evi_df = data["evi"]

    c_row = profile["evi_row"]
    contrib = profile["contributions"]
    country_name = profile["country"]
    subregion = profile["subregion"]
    feature_type = profile["feature_type"]
    n_dims = int(c_row["primary_dimensions_available"])
    evi_score = c_row["evi_primary_score"]

    if is_filtered_out:
        return {
            "iso3": iso3,
            "country": country_name,
            "subregion": subregion,
            "feature_type": feature_type,
            "evi_primary_score": float(evi_score) if pd.notna(evi_score) else np.nan,
            "evi_category": str(c_row["evi_category"]),
            "evi_coverage_status": str(c_row["evi_coverage_status"]),
            "primary_dimensions_available": n_dims,
            "status": "filtered_out",
            "status_message": (
                f"{country_name} ({iso3}) is excluded by active dashboard filters. "
                "Adjust filters to inspect recommendations for this country."
            ),
            "observed_evidence_signals": [],
            "recommendations": [],
            "assessment_investigation_options": [],
            "contextual_indicators": [],
            "non_triggered_observations": [],
            "unmeasured_conditional_options": UNMEASURED_CONDITIONAL_OPTIONS,
            "quarantined_notice": (
                f"Quarantined indicator `{QUARANTINED_INDICATOR_ID}` is excluded from all "
                "recommendation rules due to unverified definition and unit."
            ),
        }

    if n_dims == 0 or pd.isna(evi_score):
        return {
            "iso3": iso3,
            "country": country_name,
            "subregion": subregion,
            "feature_type": feature_type,
            "evi_primary_score": np.nan,
            "evi_category": str(c_row["evi_category"]),
            "evi_coverage_status": str(c_row["evi_coverage_status"]),
            "primary_dimensions_available": 0,
            "status": "insufficient_evidence",
            "status_message": INSUFFICIENT_EVIDENCE_MESSAGE,
            "observed_evidence_signals": [],
            "recommendations": [],
            "assessment_investigation_options": [],
            "contextual_indicators": [],
            "non_triggered_observations": [
                f"{country_name} ({iso3}) has no valid observations in either primary EVI dimension "
                "(Learning or Gender). Missing values are preserved as NaN and never treated as zero."
            ],
            "unmeasured_conditional_options": UNMEASURED_CONDITIONAL_OPTIONS,
            "quarantined_notice": (
                f"Quarantined indicator `{QUARANTINED_INDICATOR_ID}` is excluded from all "
                "recommendation rules due to unverified definition and unit."
            ),
        }

    coverage_label = (
        "Complete 2/2 Country" if n_dims == 2 else "Partial 1/2 Country (Weight Renormalised)"
    )
    dominant_dim = contrib.get("dominant_dimension")

    observed_signals: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []
    assessment_options: List[Dict[str, Any]] = []
    contextual_indicators: List[Dict[str, Any]] = []
    non_triggered: List[str] = []

    # Descriptive EVI Composition Signal (Informational only — never a programme trigger)
    if dominant_dim:
        observed_signals.append(
            {
                "dimension": "Constructed EVI Composition (Descriptive Context Only)",
                "indicator": "evi_primary_score",
                "observed_value": (
                    f"Provisional EVI = {float(evi_score):.2f}/100 ({c_row['evi_category']}); "
                    f"larger relative contributor: {dominant_dim}"
                ),
                "observation_year": _fmt_year(c_row.get("evi_year_max")),
                "verification_status": "Constructed Provisional Analytical Index (Not an Official Ranking)",
                "empirical_context": (
                    "Relative EVI composition explains score structure only; dominant-dimension status "
                    "alone does not trigger an intervention programme."
                ),
            }
        )

    # -------------------------------------------------------------------------
    # 1. LEARNING DIMENSION (LAYS — EVI-Eligible Provisional Indicator)
    # -------------------------------------------------------------------------
    lays_val = c_row.get("lays")
    lays_yr = _fmt_year(c_row.get("lays_year"))
    learn_vuln = c_row.get("learning_vulnerability")

    if pd.notna(lays_val) and pd.notna(learn_vuln):
        lays_f = float(lays_val)
        learn_vuln_f = float(learn_vuln)
        lays_temp = _evaluate_temporal_median(
            evi_df=evi_df,
            value_col="lays",
            year_col="lays_year",
            target_year=lays_yr,
            target_iso3=iso3,
        )

        observed_signals.append(
            {
                "dimension": "Learning Outcomes (LAYS)",
                "indicator": "lays",
                "observed_value": f"{lays_f:.2f} years (normalised vulnerability: {learn_vuln_f:.2f}/100)",
                "observation_year": lays_yr,
                "verification_status": "Eligible for Primary EVI (Provisional Unit — unit_verified=False)",
                "empirical_context": lays_temp["comparability_status"],
            }
        )

        if not lays_temp["temporally_comparable"]:
            assessment_options.append(
                {
                    "option_name": "Temporally Limited Learning Observation — National Assessment Review",
                    "supporting_indicator": f"lays = {lays_f:.2f} yrs ({lays_yr})",
                    "reason": (
                        f"{lays_temp['comparability_status']}. Cross-country comparison cannot be used "
                        "to trigger a programme; verify current learning outcomes locally."
                    ),
                }
            )
        elif learn_vuln_f > 0.0 and lays_f < lays_temp["cohort_median"]:
            recommendations.append(
                {
                    "country": country_name,
                    "iso3": iso3,
                    "intervention_name": "Foundational Literacy, Numeracy & Learning Recovery Support",
                    "intervention_category": "Foundational literacy and numeracy support / Learning recovery programmes",
                    "rationale": (
                        f"{country_name} records {lays_f:.2f} Learning-Adjusted Years of Schooling (LAYS) "
                        f"in {lays_yr} (normalised learning vulnerability: {learn_vuln_f:.2f}/100), which is "
                        f"below the contemporaneous peer median of {lays_temp['cohort_median']:.2f} years "
                        f"across {lays_temp['cohort_count']} other African countries observed in "
                        f"{lays_temp['cohort_year_min']}–{lays_temp['cohort_year_max']}. Because LAYS is a "
                        "composite indicator with provisional registry unit status, local learning diagnostics "
                        "are required before implementation."
                    ),
                    "supporting_indicators": ["lays", "learning_vulnerability"],
                    "observed_values": f"LAYS = {lays_f:.2f} years; Learning Vulnerability = {learn_vuln_f:.2f}/100",
                    "observation_years": [lays_yr] if lays_yr is not None else [],
                    "evidence_classification": (
                        "Eligible for Primary EVI (Provisional Unit — unit_verified=False in registry)"
                    ),
                    "evidence_strength_label": f"Candidate Intervention Requiring Local Validation ({coverage_label})",
                    "evidence_signal_score": round(learn_vuln_f, 2),
                    "evidence_signal_formula": (
                        "Inverted min-max normalised LAYS across African sample: "
                        "((max_lays - country_lays) / (max_lays - min_lays)) * 100 "
                        "(reflects relative dataset position, not predicted programme effectiveness)"
                    ),
                    "why_relevant": (
                        "Structured pedagogy and targeted foundational learning recovery align with low "
                        "learning-adjusted years of schooling once local grade-level assessments confirm need."
                    ),
                    "missing_information": (
                        "Grade-specific reading/mathematics assessment scores, sub-national disparities, "
                        "teacher availability, and instructional material coverage."
                    ),
                    "implementation_preconditions": (
                        "Confirm national curriculum alignment, language-of-instruction policy, and "
                        "ministry/district delivery capacity."
                    ),
                    "local_validation_checks": (
                        "Verify through national learning assessments whether low LAYS reflects early dropout "
                        "or low classroom learning gains before scaling."
                    ),
                    "suggested_monitoring_outcomes": [
                        "Change in early-grade reading and numeracy proficiency on validated national assessments",
                        "Follow-up Learning-Adjusted Years of Schooling (LAYS) in subsequent reporting cycles",
                    ],
                    "disclaimer": CANDIDATE_DISCLAIMER,
                }
            )
        else:
            assessment_options.append(
                {
                    "option_name": "Routine Learning Quality Monitoring & Sub-National Diagnostic",
                    "supporting_indicator": f"lays = {lays_f:.2f} yrs ({lays_yr})",
                    "reason": (
                        f"Observed LAYS ({lays_f:.2f} yrs) is at or above the contemporaneous peer median "
                        f"({lays_temp['cohort_median']:.2f} yrs across {lays_temp['cohort_count']} other countries); "
                        "a national learning-recovery programme is not triggered without sub-national disparity evidence."
                    ),
                }
            )
    else:
        non_triggered.append(
            "Learning dimension (`lays`): missing for this country; no learning recommendation generated."
        )

    # -------------------------------------------------------------------------
    # 2. GENDER PARITY DIMENSION (Level-Specific Same-Year Matched Pairs)
    # Phase 5 convention: signed_gap = male_value_at_matched_year - female_value_at_matched_year
    #   > 0 => lower female enrolment than male enrolment
    #   < 0 => lower male enrolment than female enrolment
    # -------------------------------------------------------------------------
    gender_levels = [
        (
            "Primary",
            "net_enrolment_primary_female / net_enrolment_primary_male",
            "gender_primary_abs_gap",
            "gender_primary_signed_gap",
            "gender_primary_matched_year",
        ),
        (
            "Secondary",
            "net_enrolment_secondary_female / net_enrolment_secondary_male",
            "gender_secondary_abs_gap",
            "gender_secondary_signed_gap",
            "gender_secondary_matched_year",
        ),
        (
            "Tertiary",
            "gross_enrolment_tertiary_female / gross_enrolment_tertiary_male",
            "gender_tertiary_abs_gap",
            "gender_tertiary_signed_gap",
            "gender_tertiary_matched_year",
        ),
    ]

    for lvl_name, ind_pair_label, abs_col, sign_col, yr_col in gender_levels:
        abs_val = c_row.get(abs_col)
        sign_val = c_row.get(sign_col)
        yr_val = _fmt_year(c_row.get(yr_col))

        if pd.notna(abs_val) and pd.notna(sign_val):
            abs_f = float(abs_val)
            sign_f = float(sign_val)
            lvl_temp = _evaluate_temporal_median(
                evi_df=evi_df,
                value_col=abs_col,
                year_col=yr_col,
                target_year=yr_val,
                target_iso3=iso3,
            )

            if np.isclose(abs_f, 0.0, atol=1e-6):
                direction_desc = "exact female-male parity (0.00 percentage points gap)"
            elif sign_f > 0:
                direction_desc = f"female enrolment lower than male by {abs_f:.2f} percentage points (M - F = {sign_f:+.2f})"
            else:
                direction_desc = f"male enrolment lower than female by {abs_f:.2f} percentage points (M - F = {sign_f:+.2f})"

            observed_signals.append(
                {
                    "dimension": f"Gender Enrolment Parity ({lvl_name})",
                    "indicator": ind_pair_label,
                    "observed_value": direction_desc,
                    "observation_year": yr_val,
                    "verification_status": "Eligible for Primary EVI (Provisional Unit — unit_verified=False)",
                    "empirical_context": lvl_temp["comparability_status"],
                }
            )

            if np.isclose(abs_f, 0.0, atol=1e-6):
                non_triggered.append(
                    f"{lvl_name} same-year gender pair ({yr_val}): exact parity observed (|F - M| = 0.00 pts); "
                    f"no {lvl_name.lower()}-level disparity intervention triggered."
                )
            elif not lvl_temp["temporally_comparable"]:
                assessment_options.append(
                    {
                        "option_name": f"Temporally Limited {lvl_name} Parity Observation — Current EMIS Verification",
                        "supporting_indicator": f"{lvl_name} |F - M| = {abs_f:.2f} pts (M - F = {sign_f:+.2f}, {yr_val})",
                        "reason": (
                            f"{lvl_temp['comparability_status']}. Because a defensible contemporaneous cross-country "
                            f"comparison cannot be established for {yr_val}, this observation is routed to local "
                            "verification rather than triggering a programme."
                        ),
                    }
                )
            elif abs_f > lvl_temp["cohort_median"]:
                if sign_f > 0:
                    disadvantaged_group = "female learners (male enrolment exceeds female enrolment)"
                    target_focus = "girls' enrolment, scholarship/stipend support, and transition retention"
                else:
                    disadvantaged_group = "male learners (female enrolment exceeds male enrolment)"
                    target_focus = "boys' enrolment, retention outreach, and opportunity-cost mitigation"

                signal_score = round(min(100.0, abs_f * 2.0), 2)

                recommendations.append(
                    {
                        "country": country_name,
                        "iso3": iso3,
                        "intervention_name": f"Gender-Responsive {lvl_name} Education Access & Retention Support",
                        "intervention_category": "Gender-responsive education access and retention",
                        "rationale": (
                            f"At the {lvl_name.lower()} level in {yr_val}, {country_name} exhibits a same-year "
                            f"enrolment gap of {abs_f:.2f} percentage points (M - F = {sign_f:+.2f}), "
                            f"indicating lower participation among {disadvantaged_group}. This exceeds the "
                            f"contemporaneous peer median {lvl_name.lower()} gap of {lvl_temp['cohort_median']:.2f} pts "
                            f"across {lvl_temp['cohort_count']} other countries observed within ±{TEMPORAL_WINDOW_YEARS} yrs "
                            f"[{lvl_temp['cohort_year_min']}–{lvl_temp['cohort_year_max']}]. This finding is "
                            f"specific to the {lvl_name.lower()} level and is not generalised to other levels."
                        ),
                        "supporting_indicators": [ind_pair_label, "gender_inequality_score"],
                        "observed_values": (
                            f"{lvl_name} |F - M| gap = {abs_f:.2f} percentage points "
                            f"(Signed M - F = {sign_f:+.2f} pts)"
                        ),
                        "observation_years": [yr_val] if yr_val is not None else [],
                        "evidence_classification": (
                            "Eligible for Primary EVI (Provisional Unit — unit_verified=False in registry)"
                        ),
                        "evidence_strength_label": f"Candidate Intervention Requiring Local Validation ({coverage_label})",
                        "evidence_signal_score": signal_score,
                        "evidence_signal_formula": (
                            "Level-specific linear gap index: min(100, |Female - Male| * 2.0) "
                            "(reflects observed parity gap magnitude, not predicted effectiveness)"
                        ),
                        "why_relevant": (
                            f"Level-targeted support focused on {target_focus} corresponds directly to the "
                            f"observed {lvl_name.lower()}-level enrolment disparity once verified locally."
                        ),
                        "missing_information": (
                            f"Sub-national/rural-urban breakdown of {lvl_name.lower()} enrolment, socio-economic "
                            "barriers, and updated administrative enrolment records beyond the matched year."
                        ),
                        "implementation_preconditions": (
                            f"Confirm current {lvl_name.lower()}-level enrolment figures because the matched "
                            f"observation is from {yr_val}."
                        ),
                        "local_validation_checks": (
                            f"Verify whether the {yr_val} {lvl_name.lower()} disparity persists in current "
                            "school census records and identify local barriers affecting the disadvantaged group."
                        ),
                        "suggested_monitoring_outcomes": [
                            f"Reduction in absolute female-male {lvl_name.lower()} enrolment gap (|F - M|)",
                            f"Female and male {lvl_name.lower()} enrolment and completion rates over follow-up years",
                        ],
                        "disclaimer": CANDIDATE_DISCLAIMER,
                    }
                )
            else:
                assessment_options.append(
                    {
                        "option_name": f"{lvl_name}-Level Gender Parity Monitoring & Local Review",
                        "supporting_indicator": f"{lvl_name} |F - M| = {abs_f:.2f} pts (M - F = {sign_f:+.2f}, {yr_val})",
                        "reason": (
                            f"Observed {lvl_name.lower()} gap ({abs_f:.2f} pts) is at or below the contemporaneous "
                            f"peer median ({lvl_temp['cohort_median']:.2f} pts across {lvl_temp['cohort_count']} "
                            "other countries); a targeted programme is not triggered without sub-national disparity evidence."
                        ),
                    }
                )
        else:
            non_triggered.append(
                f"{lvl_name} same-year gender pair: missing for this country; no {lvl_name.lower()}-level "
                "gender recommendation generated."
            )

    # -------------------------------------------------------------------------
    # 3. CONTEXTUAL OUT-OF-SCHOOL HEADCOUNT (Raw Count Only — Cannot Establish Rate/Priority)
    # -------------------------------------------------------------------------
    oos_count = c_row.get("oos_children_total_context_count")
    oos_yr = _fmt_year(c_row.get("oos_children_total_year"))

    if pd.notna(oos_count):
        oos_int = int(round(float(oos_count)))
        contextual_indicators.append(
            {
                "indicator": "oos_children_total (derived from male + female counts)",
                "observed_value": f"{oos_int:,} children (raw headcount — NOT a rate)",
                "observation_year": oos_yr,
                "classification": "Contextual Indicator Only (No School-Age Population Denominator)",
                "analytical_limitation": (
                    "Presents observed headcount scale only; cannot establish out-of-school prevalence "
                    "rate or cross-country severity without an age-specific population denominator."
                ),
            }
        )
        if oos_int > 0:
            assessment_options.append(
                {
                    "option_name": "Out-of-School Denominator & Local Catchment Assessment (Contextual)",
                    "supporting_indicator": f"oos_children_total = {oos_int:,} children ({oos_yr}) [raw count]",
                    "reason": (
                        f"Observed headcount of {oos_int:,} out-of-school children ({oos_yr}) provides contextual "
                        "scale only. Pair with school-age population denominators and district registers to "
                        "determine prevalence rates before designing re-enrolment outreach."
                    ),
                }
            )
    else:
        non_triggered.append(
            "Out-of-school contextual count (`oos_children_total`): missing for this country."
        )

    # -------------------------------------------------------------------------
    # 4. PROVISIONAL SENSITIVITY PROXY (No Formal Education Share — Sensitivity Only)
    # -------------------------------------------------------------------------
    nfe_share = c_row.get("no_formal_education_share_provisional")
    nfe_yr = _fmt_year(c_row.get("no_formal_education_share_year"))

    if pd.notna(nfe_share):
        nfe_f = float(nfe_share)
        contextual_indicators.append(
            {
                "indicator": "no_formal_education_share",
                "observed_value": f"{nfe_f:.2f}% (PROVISIONAL sensitivity proxy)",
                "observation_year": nfe_yr,
                "classification": "Sensitivity-Only Provisional Proxy (unit_verified=False; excluded from Primary EVI)",
                "analytical_limitation": (
                    "Unit and age-group definition are unverified; must not be inferred to measure "
                    "current school-age exclusion."
                ),
            }
        )
        if nfe_f > 0.0:
            assessment_options.append(
                {
                    "option_name": "Survey Metadata & Cohort Definition Review (Sensitivity Proxy)",
                    "supporting_indicator": f"no_formal_education_share = {nfe_f:.2f}% ({nfe_yr}) [PROVISIONAL]",
                    "reason": (
                        "Preserved strictly as a sensitivity-only indicator. Verify age-cohort coverage and "
                        "survey documentation before using this indicator for programme design."
                    ),
                }
            )
    else:
        non_triggered.append(
            "Provisional `no_formal_education_share`: missing for this country."
        )

    if recommendations:
        status = "recommendations_generated"
        status_msg = (
            f"Generated {len(recommendations)} candidate intervention(s) requiring local validation "
            f"for {country_name} ({iso3})."
        )
    else:
        status = "assessment_only"
        status_msg = (
            f"Available evidence does not justify a country-specific programme recommendation for "
            f"{country_name} ({iso3}); see observed evidence signals and local assessment options below."
        )

    return {
        "iso3": iso3,
        "country": country_name,
        "subregion": subregion,
        "feature_type": feature_type,
        "evi_primary_score": float(evi_score),
        "evi_category": str(c_row["evi_category"]),
        "evi_coverage_status": str(c_row["evi_coverage_status"]),
        "primary_dimensions_available": n_dims,
        "status": status,
        "status_message": status_msg,
        "observed_evidence_signals": observed_signals,
        "recommendations": recommendations,
        "assessment_investigation_options": assessment_options,
        "contextual_indicators": contextual_indicators,
        "non_triggered_observations": non_triggered,
        "unmeasured_conditional_options": UNMEASURED_CONDITIONAL_OPTIONS,
        "quarantined_notice": (
            f"Quarantined indicator `{QUARANTINED_INDICATOR_ID}` is excluded from all "
            "recommendation rules due to unverified definition and unit."
        ),
    }


def load_and_recommend(
    project_root: Path,
    iso3: str,
    is_filtered_out: bool = False,
) -> Dict[str, Any]:
    """Convenience wrapper loading Phase 3/5 data and generating recommendations for one ISO3."""
    data = load_country_analysis_data(project_root)
    return generate_country_recommendations(iso3=iso3, data=data, is_filtered_out=is_filtered_out)