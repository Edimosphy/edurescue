"""
EduRescue - Phase 10: Impact Estimation & Monitoring Page
Displays:
  1. Country Baseline Indicators (from Phase 5 evi_scores.csv)
  2. Low, Medium, and High illustrative PROJECTED planning scenarios (only when an actual Phase 9
     allocation exists for the selected country; otherwise displays:
     "No allocation available. Complete Phase 9 to view projected impact.")
  3. Country Comparison Chart (Baseline vs. Illustrative PROJECTED Low / Medium / High)
  4. Three-Stream Monitoring Dashboard keeping Proposed Allocations, Confirmed Deployments,
     and Actual Reported Outcomes strictly separated.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.country_analysis import load_country_analysis_data
from src.impact_analysis import (
    NO_ALLOCATION_MESSAGE,
    PROJECTION_DISCLAIMER,
    build_baseline_vs_projected_chart,
    estimate_country_projected_impact,
    get_country_baseline_indicators,
    load_monitoring_streams,
    record_actual_reported_outcome,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


st.set_page_config(
    page_title="Impact Estimation & Monitoring — EduRescue",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_phase10_evi() -> pd.DataFrame:
    data = load_country_analysis_data(PROJECT_ROOT)
    return data["evi"]


def main() -> None:
    try:
        evi_df = _load_phase10_evi()
    except FileNotFoundError as exc:
        st.error(f"Missing required project dataset: {exc}")
        st.stop()

    country_codes = evi_df["iso3"].tolist()
    valid_isos = set(country_codes)

    if "selected_iso3" not in st.session_state or st.session_state["selected_iso3"] not in valid_isos:
        st.session_state["selected_iso3"] = country_codes[0]

    st.title("Impact Estimation & Outcome Monitoring")
    st.caption("EduRescue — Baseline Comparison, Illustrative PROJECTED Planning Scenarios & Deployment Tracking")

    st.warning(
        f"**Analytical Disclosure:** {PROJECTION_DISCLAIMER} "
        "Proposed allocations, confirmed deployments, and actual reported outcomes are kept strictly separate. "
        "Recording a verification source in actual reported outcomes documents provenance only and does not "
        "mean independent third-party verification has occurred."
    )

    session_opt = st.session_state.get("p9_simple_opt_res") or st.session_state.get("active_phase9_opt_res")
    session_alloc_df = session_opt.get("allocations_df", pd.DataFrame()) if isinstance(session_opt, dict) else pd.DataFrame()

    streams = load_monitoring_streams(PROJECT_ROOT, session_allocations_df=session_alloc_df)
    proposed_df = streams["proposed_df"]
    confirmed_df = streams["confirmed_df"]
    actual_outcomes_df = streams["actual_outcomes_df"]

    sel_col1, sel_col2 = st.columns([1.3, 1.0])
    with sel_col1:
        country_labels = {
            row["iso3"]: f"{row['country']} ({row['iso3']}) — {row['evi_category']}"
            for _, row in evi_df.iterrows()
        }
        cur_idx = country_codes.index(st.session_state["selected_iso3"])
        selected_iso = st.selectbox(
            "Select Country:",
            options=country_codes,
            index=cur_idx,
            format_func=lambda code: country_labels.get(code, code),
        )
        if selected_iso != st.session_state["selected_iso3"]:
            st.session_state["selected_iso3"] = selected_iso

    available_scenarios: List[str] = []
    if not proposed_df.empty and "scenario_id" in proposed_df.columns:
        for sid in proposed_df["scenario_id"].dropna().astype(str).tolist():
            sid_clean = sid.strip()
            if sid_clean and sid_clean not in available_scenarios:
                available_scenarios.append(sid_clean)

    selected_scenario_id: str | None = None
    with sel_col2:
        if available_scenarios:
            selected_scenario_id = st.selectbox(
                "Phase 9 Allocation Scenario:",
                options=available_scenarios,
                index=0,
            )
        else:
            st.text_input(
                "Phase 9 Allocation Scenario:",
                value="None available",
                disabled=True,
            )

    baseline = get_country_baseline_indicators(selected_iso, evi_df)

    country_scenario_records: List[Dict[str, Any]] = []
    if selected_scenario_id is not None and not proposed_df.empty and "scenario_id" in proposed_df.columns:
        sub = proposed_df[
            (proposed_df["iso3"].notna())
            & (proposed_df["iso3"].astype(str).str.strip().str.upper() == selected_iso)
            & (proposed_df["scenario_id"].notna())
            & (proposed_df["scenario_id"].astype(str).str.strip() == selected_scenario_id)
        ]
        country_scenario_records = sub.to_dict(orient="records")

    impact_res = estimate_country_projected_impact(
        baseline=baseline,
        allocation_records=country_scenario_records,
        target_scenario_id=selected_scenario_id,
    )

    # SECTION 1 & 2: Baseline Indicators + Illustrative PROJECTED Impact
    st.divider()
    col_base, col_proj = st.columns([1.0, 1.35])

    with col_base:
        st.subheader(f"1. Baseline Indicators — {baseline['country']} ({baseline['iso3']})")
        st.caption(f"Subregion: {baseline['subregion']} | EVI Tier: {baseline['evi_category']}")
        st.dataframe(baseline["baseline_table_df"], use_container_width=True, hide_index=True)

    with col_proj:
        st.subheader("2. Illustrative PROJECTED Impact Scenarios (Low / Medium / High)")
        if not impact_res["has_any_allocation"]:
            st.info(NO_ALLOCATION_MESSAGE)
        else:
            st.caption(
                f"Scenario `{selected_scenario_id}` — {baseline['country']} ({baseline['iso3']}) "
                f"Allocation Share: Learning = **{impact_res['learning_allocation_share_pct']:.2f}%**, "
                f"Gender = **{impact_res['gender_allocation_share_pct']:.2f}%** "
                "(Illustrative PROJECTED planning scenarios only — NOT actual results)"
            )
            proj_display_cols = [
                "Scenario",
                "Result Type",
                "Baseline LAYS (yrs)",
                "PROJECTED LAYS (yrs)",
                "PROJECTED LAYS Change (yrs)",
                "Baseline Gender Ineq (0–100)",
                "PROJECTED Gender Ineq (0–100)",
                "PROJECTED Gender Ineq Change",
            ]
            st.dataframe(
                impact_res["projections_df"][proj_display_cols],
                use_container_width=True,
                hide_index=True,
            )

    # SECTION 3: Country Comparison Chart (Baseline vs. Illustrative PROJECTED)
    st.subheader("3. Country Comparison Chart: Baseline vs. Illustrative PROJECTED Scenarios")
    if not impact_res["has_any_allocation"]:
        st.info(NO_ALLOCATION_MESSAGE)
    else:
        fig_impact = build_baseline_vs_projected_chart(baseline, impact_res)
        st.plotly_chart(fig_impact, use_container_width=True)

    # SECTION 4: Three-Stream Monitoring Dashboard (Strictly Separated)
    st.divider()
    st.subheader("4. Monitoring Dashboard (Proposed vs. Confirmed vs. Actual Reported Outcomes)")

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Proposed Allocations (Planning)",
        f"{len(proposed_df)} record(s)",
        "Status: proposed (Not deployed)",
    )
    m2.metric(
        "Confirmed Deployments (Delivered)",
        f"{len(confirmed_df)} record(s)",
        "Status: confirmed_deployed",
    )
    m3.metric(
        "Actual Reported Outcomes",
        f"{len(actual_outcomes_df)} record(s)",
        "Status: actual_reported_outcome",
    )

    tab_prop, tab_conf, tab_act = st.tabs(
        [
            "Proposed Allocations (Planning)",
            "Confirmed Deployments (Delivered)",
            "Actual Reported Outcomes",
        ]
    )

    with tab_prop:
        st.caption("Proposed planning allocations from Phase 9 — NOT confirmed deliveries or actual outcomes.")
        if proposed_df.empty:
            st.info(NO_ALLOCATION_MESSAGE)
        else:
            p_cols = [
                c
                for c in [
                    "scenario_id",
                    "iso3",
                    "country",
                    "intervention_name",
                    "resource_type",
                    "allocated_quantity",
                    "allocation_share_pct",
                    "unit",
                    "allocation_status",
                ]
                if c in proposed_df.columns
            ]
            st.dataframe(proposed_df[p_cols], use_container_width=True, hide_index=True)

    with tab_conf:
        st.caption("Only allocations explicitly confirmed with delivery evidence appear in `confirmed_deployments.csv`.")
        if confirmed_df.empty:
            st.info(
                "No confirmed deployments recorded yet. Confirm an allocation on the Resource Allocation "
                "page once physical or financial delivery is verified."
            )
        else:
            c_cols = [
                c
                for c in [
                    "allocation_id",
                    "iso3",
                    "country",
                    "intervention_name",
                    "resource_type",
                    "allocated_quantity",
                    "unit",
                    "deployment_date",
                    "deployment_evidence",
                    "confirmed_by",
                    "allocation_status",
                ]
                if c in confirmed_df.columns
            ]
            st.dataframe(confirmed_df[c_cols], use_container_width=True, hide_index=True)

    with tab_act:
        st.caption(
            "Actual reported post-deployment measurements are stored separately from illustrative PROJECTED "
            "scenarios. Recording a verification source documents provenance only and does not mean "
            "independent third-party verification has occurred."
        )
        if actual_outcomes_df.empty:
            st.info("No actual post-deployment outcomes have been reported yet.")
        else:
            st.dataframe(actual_outcomes_df, use_container_width=True, hide_index=True)

        if not confirmed_df.empty:
            with st.expander("Log Actual Reported Post-Deployment Outcome", expanded=False):
                with st.form("log_actual_outcome_form"):
                    dep_options = confirmed_df["allocation_id"].astype(str).tolist()
                    sel_dep_id = st.selectbox("Confirmed Deployment ID:", options=dep_options)
                    dep_row = confirmed_df[confirmed_df["allocation_id"].astype(str) == sel_dep_id].iloc[0]

                    ind_meas = st.selectbox(
                        "Indicator Measured:",
                        options=[
                            "Learning-Adjusted Years of Schooling (LAYS)",
                            "Primary Net Enrolment Gap |F - M|",
                            "Secondary Net Enrolment Gap |F - M|",
                            "Tertiary Gross Enrolment Gap |F - M|",
                        ],
                    )
                    c_o1, c_o2, c_o3 = st.columns(3)
                    base_val_in = c_o1.number_input("Baseline Value", value=0.0, step=0.1)
                    act_val_in = c_o2.number_input("Reported Actual Value", value=0.0, step=0.1)
                    obs_dt_in = c_o3.date_input("Follow-Up Observation Date", value=date.today())

                    ver_src = st.text_input("Source / Documentation Reference (e.g., National EMIS / Survey Report)")
                    rep_by = st.text_input("Reported By (Name / Role)")

                    if st.form_submit_button("Save Actual Reported Outcome"):
                        try:
                            saved_out = record_actual_reported_outcome(
                                project_root=PROJECT_ROOT,
                                confirmed_deployment_id=sel_dep_id,
                                iso3=str(dep_row["iso3"]),
                                country=str(dep_row["country"]),
                                indicator_measured=ind_meas,
                                baseline_value=base_val_in,
                                reported_actual_value=act_val_in,
                                observation_date=obs_dt_in.isoformat(),
                                verification_source=ver_src,
                                reported_by=rep_by,
                            )
                            st.success(f"Recorded actual reported outcome `{saved_out['outcome_id']}`.")
                        except ValueError as err:
                            st.error(str(err))


if __name__ == "__main__":
    main()
    