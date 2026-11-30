"""
EduRescue - Phase 7: Country-Level Education Intelligence Page
Displays descriptive country profiles, exact Phase 5 dimension weight reproduction and
verification, registry-backed verification tiers, coverage-separated subregion comparisons
(2/2, 1/2, 0/2), and marker-first historical observation plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.country_analysis import (
    QUARANTINED_INDICATOR_ID,
    build_country_profile,
    get_country_historical_series,
    get_unmapped_country_profile,
    load_country_analysis_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


st.set_page_config(
    page_title="Country Analysis — EduRescue",
    page_icon="🌍",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _cached_load_data() -> Dict[str, pd.DataFrame]:
    return load_country_analysis_data(PROJECT_ROOT)


def _fmt_num(val: Any, suffix: str = "", decimals: int = 2) -> str:
    if pd.isna(val):
        return "N/A (Missing)"
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_yr(val: Any) -> str:
    if pd.isna(val):
        return "N/A"
    return str(int(float(val)))


def _build_historical_marker_figure(hist: Dict[str, Any], show_guide_line: bool) -> go.Figure:
    """
    Build a marker-first Plotly figure preserving exact observation years without interpolation.
    Distinguishes 'supplied' vs 'derived' observations.
    """
    df = hist["observations_df"]
    fig = go.Figure()

    if show_guide_line and len(df) >= 2:
        fig.add_trace(
            go.Scatter(
                x=df["year"],
                y=df["value"],
                mode="lines",
                line=dict(color="#9E9E9E", width=1.2, dash="dot"),
                name="Visual guide only (not interpolated)",
                hoverinfo="skip",
            )
        )

    supplied = df[df["status"].astype(str).str.lower() == "supplied"]
    derived = df[df["status"].astype(str).str.lower() != "supplied"]

    if not supplied.empty:
        fig.add_trace(
            go.Scatter(
                x=supplied["year"],
                y=supplied["value"],
                mode="markers",
                marker=dict(size=10, color="#1565C0", symbol="circle"),
                name="Supplied Observation",
                hovertemplate="Year: %{x}<br>Value: %{y:,.2f}<br>Status: Supplied<extra></extra>",
            )
        )

    if not derived.empty:
        fig.add_trace(
            go.Scatter(
                x=derived["year"],
                y=derived["value"],
                mode="markers",
                marker=dict(size=11, color="#D84315", symbol="diamond"),
                name="Derived Observation",
                hovertemplate="Year: %{x}<br>Value: %{y:,.2f}<br>Status: Derived<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"{hist['label']} ({hist['indicator_id']}) — Observed Points Only",
        xaxis_title="Observation Year (Actual Reported Years)",
        yaxis_title=f"{hist['unit']} [{hist['unit_status']}]",
        xaxis=dict(dtick=5 if hist["n_obs"] > 6 else None),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=60, b=30),
        height=390,
    )
    return fig


def main() -> None:
    try:
        data = _cached_load_data()
    except FileNotFoundError as exc:
        st.error(f"Missing Phase 3/5 dataset: {exc}")
        st.stop()

    st.title("Country-Level Education Intelligence Analysis")
    st.caption("EduRescue — Evidence-Grounded Country Diagnostics, Provenance & Temporal Audit")

    st.info(
        "**Analytical Safeguard:** All scores belong to a **constructed, provisional analytical index** "
        "(not an official ranking). Missing indicators are never filled with zero, out-of-school figures "
        "are raw counts rather than rates, and subregional comparisons separate Complete (2/2), Partial (1/2), "
        "and Insufficient (0/2) cohorts."
    )

    evi_df = data["evi"]
    country_codes = evi_df["iso3"].tolist()
    labels = {
        row["iso3"]: f"{row['country']} ({row['iso3']}) — {row['subregion']} | {row['evi_category']}"
        for _, row in evi_df.iterrows()
    }

    selected_iso = st.selectbox(
        "Select a mapped African country or territory (54 GeoJSON features):",
        options=country_codes,
        index=0,
        format_func=lambda code: labels.get(code, code),
    )

    profile = build_country_profile(selected_iso, data)
    c_row = profile["evi_row"]
    cov_row = profile["coverage_row"]
    contrib = profile["contributions"]
    sub_ctx = profile["subregion_context"]
    ev_sum = profile["evidence_summary"]

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Provisional EVI Score",
        _fmt_num(c_row["evi_primary_score"], " / 100"),
        c_row["evi_category"],
    )

    rank_str = (
        f"#{int(c_row['evi_rank_complete_2of2'])}"
        if pd.notna(c_row["evi_rank_complete_2of2"])
        else "N/A (Not 2/2 Complete)"
    )
    all_rank_str = (
        f"All-scored provisional: #{int(c_row['evi_rank_provisional_all'])}"
        if pd.notna(c_row["evi_rank_provisional_all"])
        else "Unranked"
    )
    k2.metric("Complete 2/2 Rank", rank_str, all_rank_str)

    if cov_row is not None:
        avail_groups = int(cov_row["n_verified_groups_available"])
        poss_groups = int(cov_row["n_verified_groups_possible"])
        group_metric_val = f"{avail_groups} / {poss_groups}"
    else:
        group_metric_val = "N/A"
    k3.metric(
        "Available indicator groups (X/6)",
        group_metric_val,
        f"EVI dimensions: {int(c_row['primary_dimensions_available'])}/2",
    )

    yr_span = (
        f"{_fmt_yr(c_row['evi_year_min'])}–{_fmt_yr(c_row['evi_year_max'])}"
        if pd.notna(c_row["evi_year_min"])
        else "No EVI Years"
    )
    k4.metric("EVI Component Years", yr_span, str(c_row["temporal_compatibility"]))

    # Coverage & Temporal Notices
    if pd.isna(c_row["evi_primary_score"]):
        st.error(
            f"**Insufficient Data ({profile['country']} — {profile['feature_type']}):** "
            "No valid observations exist in the primary EVI dimensions. Score remains missing (`NaN`)."
        )
    else:
        if contrib["coverage_type"] == "partial_1of2":
            st.warning(contrib["comparability_note"])
        if str(c_row["temporal_compatibility"]).startswith("Mixed-Year"):
            st.warning(
                f"**Mixed-Year Warning:** Component source years span {int(c_row['evi_year_span'])} years "
                f"({_fmt_yr(c_row['evi_year_min'])} to {_fmt_yr(c_row['evi_year_max'])})."
            )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Indicators & Verification Status",
            "2. EVI Drivers & Subregion Context",
            "3. Descriptive Evidence & Focus Areas",
            "4. Historical Observations",
            "5. Unmapped Island States (MUS & SYC)",
        ]
    )

    # TAB 1: Indicators, Verification Classification & Missingness
    with tab1:
        st.subheader(f"Indicator Inventory & Verification Classification — {profile['country']}")
        st.caption(
            "Indicator definition/unit verification status is classified directly from `indicator_registry.csv`, "
            "separate from dataset group availability."
        )

        ind_df = profile["indicators_table"].copy()
        display_ind = ind_df[
            [
                "indicator_id",
                "label",
                "value",
                "year",
                "status",
                "unit",
                "unit_status",
                "verification_tier",
                "source_file",
            ]
        ].copy()
        display_ind["value"] = display_ind["value"].apply(lambda v: _fmt_num(v, "", 2))
        display_ind["year"] = display_ind["year"].apply(_fmt_yr)
        display_ind["status"] = display_ind["status"].fillna("Missing")
        st.dataframe(display_ind, use_container_width=True, hide_index=True)

        if profile["missing_indicators"]:
            st.warning(
                f"**Missing Non-Quarantined Indicators ({len(profile['missing_indicators'])}):**"
            )
            st.dataframe(pd.DataFrame(profile["missing_indicators"]), use_container_width=True, hide_index=True)

        with st.expander("Quarantined Indicator Disclosure (Excluded from Analytical Use)", expanded=False):
            q_df = profile["quarantined_table"]
            if not q_df.empty:
                q_row = q_df.iloc[0]
                st.write(
                    f"**`{QUARANTINED_INDICATOR_ID}`** — Value: {_fmt_num(q_row['value'])} | "
                    f"Year: {_fmt_yr(q_row['year'])} | Tier: {q_row['verification_tier']}. "
                    f"Reason: {q_row['analytical_eligibility_note']}."
                )

    # TAB 2: Exact Phase 5 Weight Reproduction & Coverage-Separated Subregion Context
    with tab2:
        st.subheader("Exact Phase 5 Weight Reproduction & Dimension Contributions")
        if contrib["coverage_type"] == "insufficient":
            st.info(contrib["comparability_note"])
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Learning Contribution",
                _fmt_num(contrib["learning_contribution_pts"], " pts", 2),
                f"Calc: {contrib['calc_weight_pct_learning']:.2f}% | Exported: {contrib['exported_weight_pct_learning']:.2f}%",
            )
            c2.metric(
                "Gender Contribution",
                _fmt_num(contrib["gender_contribution_pts"], " pts", 2),
                f"Calc: {contrib['calc_weight_pct_gender']:.2f}% | Exported: {contrib['exported_weight_pct_gender']:.2f}%",
            )
            verification_badge = (
                "Weights & Sum Verified"
                if (contrib["weights_match_exported"] and contrib["sum_verified_within_tolerance"])
                else "Verification Mismatch"
            )
            c3.metric(
                "Reconstructed EVI Score",
                _fmt_num(contrib["reconstructed_score"], " / 100", 2),
                verification_badge,
            )

            if contrib["dominant_dimension"]:
                st.success(f"**Larger Contributing Dimension:** {contrib['dominant_dimension']}")
            else:
                st.warning(contrib["comparability_note"])

        st.divider()
        st.subheader(f"Subregion Comparison — {sub_ctx['subregion']} (Separated by Coverage Tier)")
        st.caption(
            "Complete (2/2), Partial (1/2), and Insufficient (0/2) cohorts are strictly separated so "
            "scores derived from different dimension sets are never conflated."
        )

        s2 = sub_ctx["complete_2of2_stats"]
        s1 = sub_ctx["partial_1of2_stats"]

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric(
            "Complete 2/2 Cohort",
            f"{s2['count']} countries",
            f"Median EVI: {_fmt_num(s2['median_score'])}" if s2["count"] > 0 else "No 2/2 countries",
        )
        sc2.metric(
            "Partial 1/2 Cohort",
            f"{s1['count']} countries",
            f"Median score: {_fmt_num(s1['median_score'])}" if s1["count"] > 0 else "No 1/2 countries",
        )
        sc3.metric(
            "Insufficient Data (0/2 Cohort)",
            f"{sub_ctx['insufficient_0of2_count']} features",
            f"Total in subregion: {sub_ctx['total_features_in_subregion']}",
        )

        st.info(f"**Subregional Rank Status:** {sub_ctx['rank_note']}")

        if not sub_ctx["complete_2of2_peers_df"].empty:
            st.markdown(
                f"**Complete (2/2) Countries in {sub_ctx['subregion']}** "
                f"(Years: {_fmt_yr(s2['year_min'])}–{_fmt_yr(s2['year_max'])}; "
                f"Mixed-year warnings: {s2['mixed_year_count']})"
            )
            st.dataframe(sub_ctx["complete_2of2_peers_df"], use_container_width=True, hide_index=True)

        if not sub_ctx["partial_1of2_peers_df"].empty:
            st.markdown(
                f"**Partial (1/2) Countries in {sub_ctx['subregion']} (Renormalised Single-Dimension Scores)** "
                f"(Years: {_fmt_yr(s1['year_min'])}–{_fmt_yr(s1['year_max'])})"
            )
            st.dataframe(sub_ctx["partial_1of2_peers_df"], use_container_width=True, hide_index=True)

        if not sub_ctx["insufficient_0of2_peers_df"].empty:
            st.markdown(f"**Insufficient Data (0/2) Features in {sub_ctx['subregion']}**")
            st.dataframe(sub_ctx["insufficient_0of2_peers_df"], use_container_width=True, hide_index=True)

    # TAB 3: Threshold-Free Descriptive Assessment & Candidate Focus Areas
    with tab3:
        st.subheader(f"Evidence-Based Descriptive Assessment — {profile['country']}")
        st.caption(
            "Descriptions below report actual observed values, years, and parity directions without "
            "arbitrary severity cut-offs or causal claims."
        )

        for item in ev_sum["observations"]:
            st.markdown(f"**{item['domain']}:** {item['finding']}")

        st.divider()
        st.subheader("Candidate Intervention Focus Areas (Non-Causal)")
        if not ev_sum["candidate_focus_areas"]:
            st.info("No candidate intervention areas generated because primary EVI indicators are missing.")
        else:
            st.dataframe(pd.DataFrame(ev_sum["candidate_focus_areas"]), use_container_width=True, hide_index=True)

        st.warning(f"**Unmeasured Dimensions & Missing Data Notice:** {ev_sum['unmeasured_notice']}")

    # TAB 4: Point-by-Point Historical Observations
    with tab4:
        st.subheader(f"Historical Observations — {profile['country']}")
        st.caption(
            "Plots display individual observed points from `observations_long.csv` without interpolating "
            "or zero-filling unobserved years. Quarantined indicators are excluded."
        )

        obs_long = data["obs_long"]
        avail_inds = sorted(
            obs_long[
                (obs_long["iso3"] == selected_iso)
                & (obs_long["indicator_id"] != QUARANTINED_INDICATOR_ID)
            ]["indicator_id"]
            .dropna()
            .unique()
            .tolist()
        )

        if not avail_inds:
            st.info(f"No historical non-quarantined observations exist for {profile['country']}.")
        else:
            reg_df = data["registry"]
            ind_label_map = {
                row["indicator_id"]: f"{row['label']} ({row['indicator_id']})"
                for _, row in reg_df.iterrows()
            }
            sel_ind = st.selectbox(
                "Select indicator to inspect historical points:",
                options=avail_inds,
                format_func=lambda iid: ind_label_map.get(iid, iid),
            )
            show_guide = st.checkbox(
                "Show dotted visual guide connecting observed points (discloses gaps; not an interpolation)",
                value=False,
            )

            hist = get_country_historical_series(selected_iso, sel_ind, obs_long, reg_df)
            st.warning(f"**Series Interpretation Notice:** {hist['series_interpretation_flag']}")

            st.plotly_chart(
                _build_historical_marker_figure(hist, show_guide_line=show_guide),
                use_container_width=True,
            )

            with st.expander("View Exact Historical Records", expanded=True):
                st.dataframe(
                    hist["observations_df"][["year", "value", "unit", "unit_status", "status", "source_file"]],
                    use_container_width=True,
                    hide_index=True,
                )

    # TAB 5: Unmapped Island States (MUS & SYC)
    with tab5:
        st.subheader("Unmapped African Island States (Mauritius & Seychelles)")
        unmapped_df = data["unmapped"]
        unmapped_isos = sorted(unmapped_df["iso3"].dropna().unique().tolist())
        sel_unmapped = st.selectbox(
            "Select unmapped island state:",
            options=unmapped_isos,
            format_func=lambda code: f"{unmapped_df[unmapped_df['iso3'] == code].iloc[0]['country']} ({code})",
        )
        u_prof = get_unmapped_country_profile(sel_unmapped, unmapped_df, data["registry"])
        st.warning(u_prof["limitation_note"])
        st.dataframe(u_prof["indicator_summary_df"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()