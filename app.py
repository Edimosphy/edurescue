"""
EduRescue - Phase 6 & Phase 8 Integrated Africa Education Vulnerability Dashboard
Uses validated Phase 4 GeoJSON boundaries, Phase 5 EVI outputs, and Phase 8 evidence-linked
intervention recommendations. Supports Plotly map-click ISO3 selection (`clickmode="event+select"`)
synchronised via st.session_state["selected_iso3"] with pages/2_Intervention_Recommendations.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from src.country_analysis import load_country_analysis_data
from src.interventions import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    generate_country_recommendations,
    resolve_map_click_selection,
)
from datetime import date
from src.optimizer import (
    DISTRIBUTION_EQUAL,
    build_allocation_coverage_choropleth,
    build_resource_allocation_choropleth,
    optimize_resource_allocation,
)
from src.resource_mapping import (
    build_country_allocation_map_frame,
    collect_and_rank_opportunities_by_category,
    create_contribution_record,
    fmt_pct_or_na,
    get_country_allocation_details,
    load_contribution_registry,
    match_and_select_top_n_opportunities,
)

from src.visualizations import (
    CATEGORY_ORDER,
    build_category_breakdown_chart,
    build_component_comparison_chart,
    build_evi_choropleth,
    build_sensitivity_comparison_chart,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


st.set_page_config(
    page_title="EduRescue — Africa Education Vulnerability Dashboard",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, pd.DataFrame]]:
    """Load validated Phase 4 GeoJSON and Phase 3/5 CSV outputs."""
    evi_path = PROCESSED_DIR / "evi_scores.csv"
    sens_path = PROCESSED_DIR / "evi_sensitivity.csv"
    unmapped_path = PROCESSED_DIR / "unmapped_african_observations.csv"
    geo_path = RAW_DIR / "custom_geo.json"

    for p in (evi_path, sens_path, unmapped_path, geo_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    evi_df = pd.read_csv(evi_path)
    sens_df = pd.read_csv(sens_path)
    unmapped_df = pd.read_csv(unmapped_path)
    with geo_path.open("r", encoding="utf-8") as f:
        geojson = json.load(f)

    analysis_data = load_country_analysis_data(PROJECT_ROOT)
    return evi_df, sens_df, unmapped_df, geojson, analysis_data


def _fmt_metric(val: Any, suffix: str = "", decimals: int = 2) -> str:
    if pd.isna(val):
        return "N/A (Missing)"
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_year(val: Any) -> str:
    if pd.isna(val):
        return "N/A"
    return str(int(float(val)))


def main() -> None:
    try:
        evi_df, sens_df, unmapped_df, geojson, analysis_data = load_dashboard_data()
    except FileNotFoundError as exc:
        st.error(f"Missing Phase 4/5 data file: {exc}")
        st.info("Please ensure Phase 3, Phase 4, and Phase 5 scripts have been run first.")
        st.stop()

    # Header & Mandatory Analytical Disclaimer
    st.title("EduRescue — Africa Education Vulnerability Dashboard")
    st.caption("Turning Education Data into Targeted Action for a Better-Educated Africa")

    st.warning(
        "**Methodological Notice:** The Education Vulnerability Index (EVI) displayed here is a "
        "**constructed, provisional analytical index** derived from available Learning-Adjusted Years "
        "of Schooling (`lays`) and same-year matched gender enrolment pairs. It is **not** an official "
        "international ranking. Out-of-school rates, retention, and infrastructure indicators are absent "
        "from the supplied datasets and are never fabricated or imputed as zero."
    )

    # Sidebar Filters
    st.sidebar.header("Dashboard Filters")

    map_color_mode = st.sidebar.radio(
        "Map Colour Mode",
        options=["score", "category"],
        format_func=lambda m: (
            "Continuous EVI Score (0–100)" if m == "score" else "Vulnerability Category Tiers"
        ),
        index=0,
    )

    subregions = sorted(evi_df["subregion"].dropna().unique().tolist())
    selected_subregions = st.sidebar.multiselect(
        "Subregion",
        options=subregions,
        default=subregions,
    )

    available_categories = [c for c in CATEGORY_ORDER if c in set(evi_df["evi_category"].dropna())]
    selected_categories = st.sidebar.multiselect(
        "Vulnerability Category",
        options=available_categories,
        default=available_categories,
    )

    coverage_options = sorted(evi_df["evi_coverage_status"].dropna().unique().tolist())
    selected_coverage = st.sidebar.multiselect(
        "Primary Dimension Coverage",
        options=coverage_options,
        default=coverage_options,
    )

    temporal_options = sorted(evi_df["temporal_compatibility"].dropna().unique().tolist())
    selected_temporal = st.sidebar.multiselect(
        "Temporal Compatibility",
        options=temporal_options,
        default=temporal_options,
    )

    # Apply filters
    mask = (
        evi_df["subregion"].isin(selected_subregions)
        & evi_df["evi_category"].isin(selected_categories)
        & evi_df["evi_coverage_status"].isin(selected_coverage)
        & evi_df["temporal_compatibility"].isin(selected_temporal)
    )
    filtered_df = evi_df[mask].copy()
    filtered_isos = set(filtered_df["iso3"].tolist())
    filtered_out_isos = [iso for iso in evi_df["iso3"].tolist() if iso not in filtered_isos]

    country_options = evi_df["iso3"].tolist()
    valid_isos = set(country_options)
    scored_isos = set(evi_df.loc[evi_df["evi_primary_score"].notna(), "iso3"].tolist())

    if "selected_iso3" not in st.session_state or st.session_state["selected_iso3"] not in valid_isos:
        default_iso = filtered_df.iloc[0]["iso3"] if not filtered_df.empty else country_options[0]
        st.session_state["selected_iso3"] = default_iso

    # Top KPI Summary Metrics (computed directly from actual Phase 5 data)
    total_geo_features = int(len(evi_df))
    total_scored = int(evi_df["evi_primary_score"].notna().sum())
    complete_2of2 = int((evi_df["primary_dimensions_available"] == 2).sum())
    partial_1of2 = int((evi_df["primary_dimensions_available"] == 1).sum())
    insufficient_0of2 = int((evi_df["primary_dimensions_available"] == 0).sum())
    critical_count = int((evi_df["evi_category"] == "Critical Vulnerability").sum())
    high_count = int((evi_df["evi_category"] == "High Vulnerability").sum())
    critical_or_high = critical_count + high_count
    mixed_year_count = int(
        evi_df["temporal_compatibility"].str.startswith("Mixed-Year").sum()
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("GeoJSON Features", f"{total_geo_features}", f"{len(filtered_df)} matching filter")
    k2.metric("Scored Countries", f"{total_scored} / {total_geo_features}", f"{insufficient_0of2} insufficient data")
    k3.metric("Complete (2/2 Dims)", f"{complete_2of2}", f"{partial_1of2} partial (1/2 dims)")
    k4.metric("Critical / High Tier", f"{critical_or_high}", f"{critical_count} Critical, {high_count} High")
    k5.metric("Mixed-Year Warnings", f"{mixed_year_count}", "Span > 5 years")

    # Main Map & Summary Charts
    map_col, chart_col = st.columns([1.65, 1.0])

    with map_col:
        st.caption("Tip: Click any country on the map to inspect its EVI profile and candidate interventions below.")
        active_map_view = st.radio(
            "Africa Map View",
            options=[
                "View 1: EVI Vulnerability Map",
                "View 2: Resource Allocation Map",
                "View 3: Allocation Priority and Coverage Map",
            ],
            index=0,
            horizontal=True,
        )
        dash_top_n = st.session_state.get("dash_alloc_top_n", 5)
        if active_map_view != "View 1: EVI Vulnerability Map":
            dash_top_n = st.radio(
                "Allocation Map Selection",
                options=[5, 10],
                format_func=lambda n: f"Top {n} Opportunities",
                index=0 if dash_top_n == 5 else 1,
                horizontal=True,
            )
            st.session_state["dash_alloc_top_n"] = dash_top_n

        opp_bundle = None
        dash_sel_res = None
        dash_opt_res = None
        dash_map_df = None
        alloc_calc_error = None
        try:
            opp_bundle = collect_and_rank_opportunities_by_category(
                analysis_data, filtered_out_isos=filtered_out_isos
            )
            active_contribs = load_contribution_registry(PROJECT_ROOT, latest_only=True)
            dash_contrib = (
                active_contribs[0]
                if active_contribs
                else create_contribution_record(
                    contributor_name="Dashboard Planning Preview",
                    resource_type="Foundational Literacy & Numeracy Learning Kits",
                    quantity=100,
                    availability_date=date.today().isoformat(),
                    provenance_source="Main dashboard interactive planning preview",
                )
            )
            dash_sel_res = match_and_select_top_n_opportunities(
                contribution=dash_contrib,
                ranked_by_category=opp_bundle["ranked_by_category"],
                top_n=dash_top_n,
            )
            dash_opt_res = optimize_resource_allocation(
                contribution=dash_contrib,
                selected_opportunities_df=dash_sel_res["selected_df"],
                distribution_rule=DISTRIBUTION_EQUAL,
            )
            dash_map_df = build_country_allocation_map_frame(
                evi_df=evi_df,
                opp_bundle=opp_bundle,
                selection_result=dash_sel_res,
                optimization_result=dash_opt_res,
                filtered_out_isos=filtered_out_isos,
            )
        except Exception as exc:
            alloc_calc_error = str(exc)

        if active_map_view == "View 2: Resource Allocation Map" and dash_map_df is not None:
            fig_map = build_resource_allocation_choropleth(map_df=dash_map_df, geojson=geojson)
        elif active_map_view == "View 3: Allocation Priority and Coverage Map" and dash_map_df is not None:
            fig_map = build_allocation_coverage_choropleth(map_df=dash_map_df, geojson=geojson)
        else:
            if active_map_view != "View 1: EVI Vulnerability Map" and alloc_calc_error:
                st.warning(f"Allocation view unavailable ({alloc_calc_error}); showing EVI Vulnerability Map.")
            fig_map = build_evi_choropleth(
                evi_df=evi_df,
                geojson=geojson,
                color_mode=map_color_mode,
                filtered_isos=filtered_isos,
            )
            fig_map.update_layout(clickmode="event+select")
        map_event = st.plotly_chart(
            fig_map,
            use_container_width=True,
            key="main_africa_evi_map",
            on_select="rerun",
            selection_mode="points",
        )
        click_result = resolve_map_click_selection(
            selection_event=map_event,
            valid_isos=valid_isos,
            scored_isos=scored_isos,
            filtered_isos=filtered_isos,
        )
        clicked_iso = click_result["iso3"] if click_result["has_selection"] else None
        if clicked_iso is not None and clicked_iso != st.session_state.get("_main_last_map_click"):
            st.session_state["_main_last_map_click"] = clicked_iso
            st.session_state["selected_iso3"] = clicked_iso
        elif clicked_iso is None:
            st.session_state["_main_last_map_click"] = None

    with chart_col:
        if filtered_df.empty:
            st.warning("No countries match the selected filters.")
        else:
            fig_cat = build_category_breakdown_chart(filtered_df)
            st.plotly_chart(fig_cat, use_container_width=True)

        # Unmapped Island States Disclosure (MUS & SYC)
        mus_syc = (
            unmapped_df.groupby(["iso3", "country"], as_index=False)
            .agg(
                observations=("value", "count"),
                indicators=("indicator_id", "nunique"),
                year_min=("year", "min"),
                year_max=("year", "max"),
            )
        )
        with st.expander("Unmapped Island States (No GeoJSON Polygon): MUS & SYC", expanded=True):
            st.caption(
                "Mauritius (MUS) and Seychelles (SYC) appear in the raw CSVs but have no boundary "
                "polygons in `custom_geo.json`. Their observations are preserved separately and never fabricated on the map."
            )
            st.dataframe(mus_syc, use_container_width=True, hide_index=True)

    st.divider()

    # Country-Level Inspection Section (Synchronised with Map Click & Phase 8 Page)
    st.subheader("Country-Level EVI & Indicator Inspection")

    country_labels = {
        row["iso3"]: f"{row['country']} ({row['iso3']}) — {row['evi_category']}"
        for _, row in evi_df.iterrows()
    }

    current_idx = country_options.index(st.session_state["selected_iso3"])
    selected_iso = st.selectbox(
        "Select a country or territory to inspect (or click directly on the map above):",
        options=country_options,
        index=current_idx,
        format_func=lambda code: country_labels.get(code, code),
    )
    if selected_iso != st.session_state["selected_iso3"]:
        st.session_state["selected_iso3"] = selected_iso

    c_row = evi_df[evi_df["iso3"] == selected_iso].iloc[0]
    sens_match = sens_df[sens_df["iso3"] == selected_iso]
    is_selected_filtered_out = selected_iso not in filtered_isos

    if is_selected_filtered_out:
        st.warning(
            f"**Filter Notice:** {c_row['country']} ({selected_iso}) is currently excluded by your active "
            "sidebar filters. Actual stored indicators are shown below, while filter-excluded recommendations "
            "are suppressed."
        )

    # Country headline metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Provisional EVI Score",
        _fmt_metric(c_row["evi_primary_score"], " / 100"),
        c_row["evi_category"],
    )
    rank_2of2_str = (
        f"#{int(c_row['evi_rank_complete_2of2'])}"
        if pd.notna(c_row["evi_rank_complete_2of2"])
        else "N/A (Not 2/2 Complete)"
    )
    rank_all_str = (
        f"Provisional all-scored: #{int(c_row['evi_rank_provisional_all'])}"
        if pd.notna(c_row["evi_rank_provisional_all"])
        else "Unranked"
    )
    m2.metric("Complete 2/2 Rank", rank_2of2_str, rank_all_str)
    m3.metric(
        "Dimension Coverage",
        f"{int(c_row['primary_dimensions_available'])} / {int(c_row['primary_dimensions_possible'])}",
        c_row["evi_coverage_status"],
    )
    year_span_str = (
        f"{_fmt_year(c_row['evi_year_min'])}–{_fmt_year(c_row['evi_year_max'])}"
        if pd.notna(c_row["evi_year_min"])
        else "No EVI Years"
    )
    m4.metric("Component Years", year_span_str, c_row["temporal_compatibility"])

    # Warnings & Data Quality Flags for Selected Country
    if pd.isna(c_row["evi_primary_score"]):
        st.error(
            f"**Insufficient Data ({c_row['country']} — {c_row['feature_type']}):** "
            "No valid `lays` or same-year gender pair observations exist in the supplied datasets. "
            "Score is intentionally left missing (`NaN`) and is never treated as zero."
        )
    else:
        if int(c_row["primary_dimensions_available"]) == 1:
            st.warning(
                f"**Partial Coverage Notice ({c_row['country']}):** Only 1 of 2 primary EVI dimensions "
                "is available. Its weight has been renormalised to 100% on the available dimension, "
                "and it is excluded from the strict 2/2 complete ranking."
            )
        if str(c_row["temporal_compatibility"]).startswith("Mixed-Year"):
            st.warning(
                f"**Temporal Compatibility Warning:** Component source years span "
                f"{int(c_row['evi_year_span'])} years ({_fmt_year(c_row['evi_year_min'])} to "
                f"{_fmt_year(c_row['evi_year_max'])}). Interpret cross-indicator comparisons with caution."
            )

    st.info(f"**Analytical Warnings & Limitations:** {c_row['analytical_warnings']}")

    # Detailed Indicator Table & Sensitivity Chart
    det_col, sens_col = st.columns([1.15, 1.0])

    with det_col:
        st.markdown("**Available Indicators, Weights & Source Years**")
        gender_years = [
            c_row["gender_primary_matched_year"],
            c_row["gender_secondary_matched_year"],
            c_row["gender_tertiary_matched_year"],
        ]
        valid_g_years = [int(float(y)) for y in gender_years if pd.notna(y)]
        gender_yr_summary = (
            f"{min(valid_g_years)}–{max(valid_g_years)}"
            if valid_g_years and min(valid_g_years) != max(valid_g_years)
            else (str(valid_g_years[0]) if valid_g_years else "N/A")
        )

        gender_w_col = (
            "primary_weight_pct_gender_inequality_score"
            if "primary_weight_pct_gender_inequality_score" in c_row.index
            else "primary_weight_pct_gender_inequality"
        )

        detail_rows = [
            {
                "Component / Indicator": "Learning Vulnerability (Inverted LAYS)",
                "Raw Value": _fmt_metric(c_row["lays"], " yrs"),
                "Normalised Vulnerability (0–100)": _fmt_metric(c_row["learning_vulnerability"]),
                "Applied Weight": _fmt_metric(c_row["primary_weight_pct_learning_vulnerability"], "%"),
                "Source Year": _fmt_year(c_row["lays_year"]),
            },
            {
                "Component / Indicator": "Gender Inequality (Composite Same-Year)",
                "Raw Value": f"{int(c_row['gender_levels_available'])}/3 levels matched",
                "Normalised Vulnerability (0–100)": _fmt_metric(c_row["gender_inequality_score"]),
                "Applied Weight": _fmt_metric(c_row[gender_w_col], "%"),
                "Source Year": gender_yr_summary,
            },
            {
                "Component / Indicator": "  • Primary Net Enrolment Gap |F - M|",
                "Raw Value": (
                    f"{float(c_row['gender_primary_abs_gap']):.2f} pts (M-F: {float(c_row['gender_primary_signed_gap']):+.2f})"
                    if pd.notna(c_row["gender_primary_abs_gap"])
                    else "N/A (Missing)"
                ),
                "Normalised Vulnerability (0–100)": "Included in gender composite"
                if pd.notna(c_row["gender_primary_abs_gap"])
                else "N/A",
                "Applied Weight": "Sub-component",
                "Source Year": _fmt_year(c_row["gender_primary_matched_year"]),
            },
            {
                "Component / Indicator": "  • Secondary Net Enrolment Gap |F - M|",
                "Raw Value": (
                    f"{float(c_row['gender_secondary_abs_gap']):.2f} pts (M-F: {float(c_row['gender_secondary_signed_gap']):+.2f})"
                    if pd.notna(c_row["gender_secondary_abs_gap"])
                    else "N/A (Missing)"
                ),
                "Normalised Vulnerability (0–100)": "Included in gender composite"
                if pd.notna(c_row["gender_secondary_abs_gap"])
                else "N/A",
                "Applied Weight": "Sub-component",
                "Source Year": _fmt_year(c_row["gender_secondary_matched_year"]),
            },
            {
                "Component / Indicator": "  • Tertiary Gross Enrolment Gap |F - M|",
                "Raw Value": (
                    f"{float(c_row['gender_tertiary_abs_gap']):.2f} pts (M-F: {float(c_row['gender_tertiary_signed_gap']):+.2f})"
                    if pd.notna(c_row["gender_tertiary_abs_gap"])
                    else "N/A (Missing)"
                ),
                "Normalised Vulnerability (0–100)": "Included in gender composite"
                if pd.notna(c_row["gender_tertiary_abs_gap"])
                else "N/A",
                "Applied Weight": "Sub-component",
                "Source Year": _fmt_year(c_row["gender_tertiary_matched_year"]),
            },
            {
                "Component / Indicator": "Out-of-School Children (Contextual Count Only)",
                "Raw Value": (
                    f"{int(round(float(c_row['oos_children_total_context_count']))):,} children (NOT a rate)"
                    if pd.notna(c_row["oos_children_total_context_count"])
                    else "N/A (Missing)"
                ),
                "Normalised Vulnerability (0–100)": "Excluded (No rate denominator)",
                "Applied Weight": "0% (Context only)",
                "Source Year": _fmt_year(c_row["oos_children_total_year"]),
            },
            {
                "Component / Indicator": "No Formal Education Share (Provisional Proxy)",
                "Raw Value": _fmt_metric(c_row["no_formal_education_share_provisional"], "%"),
                "Normalised Vulnerability (0–100)": "Tested in sensitivity only",
                "Applied Weight": "0% in Primary EVI",
                "Source Year": _fmt_year(c_row["no_formal_education_share_year"]),
            },
        ]
        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)

    with sens_col:
        st.markdown("**Sensitivity Analysis (Non-Official Scenario Comparison)**")
        if sens_match.empty:
            st.info("No sensitivity analysis is available for this country.")
        else:
            fig_sens = build_sensitivity_comparison_chart(sens_match.iloc[0])
            st.plotly_chart(fig_sens, use_container_width=True)

    # Phase 8 Inline Candidate Interventions & Assessment Options for Selected Country
    st.markdown(f"**Evidence-Linked Candidate Interventions & Assessment Options — {c_row['country']} ({selected_iso})**")
    rec_bundle = generate_country_recommendations(
        iso3=selected_iso,
        data=analysis_data,
        is_filtered_out=is_selected_filtered_out,
    )
    if rec_bundle["status"] == "insufficient_evidence":
        st.error(INSUFFICIENT_EVIDENCE_MESSAGE)
    elif rec_bundle["status"] == "filtered_out":
        st.info(rec_bundle["status_message"])
    else:
        if rec_bundle["recommendations"]:
            for rec in rec_bundle["recommendations"]:
                yrs = ", ".join(str(y) for y in rec["observation_years"]) if rec["observation_years"] else "N/A"
                with st.expander(
                    f"{rec['intervention_name']} ({rec['evidence_strength_label']})",
                    expanded=False,
                ):
                    st.write(f"**Rationale:** {rec['rationale']}")
                    st.write(
                        f"**Evidence:** `{', '.join(rec['supporting_indicators'])}` — "
                        f"{rec['observed_values']} (Year(s): {yrs})"
                    )
                    st.write(f"**Local Validation Check:** {rec['local_validation_checks']}")
                    st.caption(
                        f"*{rec['disclaimer']}* — Open **Intervention Recommendations** in the left sidebar "
                        "for full diagnostics and monitoring indicators."
                    )
        else:
            st.info(rec_bundle["status_message"])

        if rec_bundle["assessment_investigation_options"]:
            with st.expander("Local Assessment / Investigation Options & Contextual Indicators", expanded=False):
                st.dataframe(
                    pd.DataFrame(rec_bundle["assessment_investigation_options"]),
                    use_container_width=True,
                    hide_index=True,
                )

    if not selected_iso or selected_iso not in set(evi_df["iso3"].dropna().tolist()):
        with st.expander("Phase 9 Resource Allocation Status ? No Country Selected", expanded=False):
            st.info("Select a valid country on the map or from the dropdown above to inspect its allocation status.")
    elif dash_opt_res is None or dash_sel_res is None or opp_bundle is None:
        with st.expander(f"Phase 9 Resource Allocation Status ? {c_row['country']} ({selected_iso})", expanded=False):
            st.info(f"Resource allocation details unavailable: {alloc_calc_error or 'No active scenario.'}")
    else:
        c_alloc_info = get_country_allocation_details(
            iso3=selected_iso,
            evi_df=evi_df,
            opp_bundle=opp_bundle,
            selection_result=dash_sel_res,
            optimization_result=dash_opt_res,
            filtered_out_isos=filtered_out_isos,
        )
        with st.expander(
            f"Phase 9 Resource Allocation Status ? {c_alloc_info['country']} ({selected_iso}): "
            f"{c_alloc_info['allocation_coverage_status']}",
            expanded=False,
        ):
            st.write(
                f"**Allocation Status:** {c_alloc_info['allocation_coverage_status']} | "
                f"**Share (% of Entered {dash_opt_res['unit']} Pool):** "
                f"{fmt_pct_or_na(c_alloc_info['allocation_share_pct'])} | "
                f"**Details:** {c_alloc_info['allocation_display']}"
            )
            if c_alloc_info.get("records"):
                records_df = pd.DataFrame(c_alloc_info["records"])
                display_cols = [
                    col
                    for col in [
                        "intervention_name",
                        "intervention_category",
                        "resource_type",
                        "allocated_quantity",
                        "allocation_share_pct",
                        "unit",
                        "selected_rank",
                        "allocation_status",
                        "evidence_signal_score",
                        "observation_years",
                    ]
                    if col in records_df.columns
                ]
                st.dataframe(records_df[display_cols], use_container_width=True, hide_index=True)
            else:
                st.info(
                    f"No eligible candidate intervention or resource allocation records are available "
                    f"for {c_alloc_info['country']} ({selected_iso}) under the active scenario."
                )

    st.divider()

    # Cross-Country Component Comparison & Filtered Table
    st.subheader("Cross-Country Component Comparison & Filtered Dataset")
    if filtered_df.empty:
        st.warning("No countries match the selected filters.")
    else:
        scored_filtered = filtered_df[filtered_df["evi_primary_score"].notna()]
        if scored_filtered.empty:
            st.info(
                "The selected filter matches only features with Insufficient Data (no EVI scores to plot)."
            )
        else:
            st.plotly_chart(
                build_component_comparison_chart(filtered_df, top_n=15),
                use_container_width=True,
            )

        with st.expander("View Filtered EVI Table (All Columns)", expanded=False):
            display_cols = [
                "iso3",
                "country",
                "subregion",
                "evi_primary_score",
                "evi_category",
                "evi_rank_complete_2of2",
                "evi_coverage_status",
                "lays",
                "lays_year",
                "gender_inequality_score",
                "evi_year_min",
                "evi_year_max",
                "temporal_compatibility",
                "oos_children_total_context_count",
                "oos_children_total_year",
            ]
            st.dataframe(filtered_df[display_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()