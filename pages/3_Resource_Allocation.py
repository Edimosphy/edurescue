"""
EduRescue - Phase 9: Simplified 3-Step Resource Contribution & Allocation Page
Step 1: Enter Available Resources (Contributor, Resource Type, Quantity, Availability Date)
Step 2: Generate Allocation (Category, Method, Eligible Country Count + Generate Allocation button)
Step 3: View Allocation Results (Interactive Africa Map, Country Details, Results Table & Optional Deployment)
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from src.country_analysis import load_country_analysis_data
from src.interventions import resolve_map_click_selection
from src.optimizer import (
    DISTRIBUTION_EQUAL,
    DISTRIBUTION_SIGNAL_PROP,
    build_allocation_coverage_choropleth,
    build_resource_allocation_choropleth,
    confirm_allocation_deployment,
    detect_available_pulp_solver,
    load_saved_scenarios,
    optimize_resource_allocation,
    save_scenario_run,
)
from src.resource_mapping import (
    CONTRIBUTION_STATUS_HYPOTHETICAL,
    CONTRIBUTION_STATUS_VERIFIED,
    RESOURCE_CATALOGUE,
    VALID_INTERVENTION_CATEGORIES,
    build_country_allocation_map_frame,
    collect_and_rank_opportunities_by_category,
    create_contribution_record,
    fmt_pct_or_na,
    get_country_allocation_details,
    load_contribution_registry,
    match_and_select_top_n_opportunities,
)
from src.visualizations import build_evi_choropleth

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


st.set_page_config(
    page_title="Resource Allocation — EduRescue",
    page_icon="📦",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_phase9_resources() -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], Dict[str, Any]]:
    data = load_country_analysis_data(PROJECT_ROOT)
    geo_path = RAW_DIR / "custom_geo.json"
    if not geo_path.exists():
        raise FileNotFoundError(f"GeoJSON file not found: {geo_path}")
    with geo_path.open("r", encoding="utf-8") as f:
        geojson = json.load(f)
    opp_bundle = collect_and_rank_opportunities_by_category(data)
    return data, geojson, opp_bundle


def _fmt_val(val: Any, suffix: str = "") -> str:
    if pd.isna(val):
        return "N/A (Missing)"
    return f"{float(val):.2f}{suffix}"


def main() -> None:
    try:
        data, geojson, opp_bundle = _load_phase9_resources()
    except FileNotFoundError as exc:
        st.error(f"Missing required project dataset: {exc}")
        st.stop()

    evi_df = data["evi"]
    country_codes = evi_df["iso3"].tolist()
    valid_isos = set(country_codes)
    scored_isos = set(evi_df.loc[evi_df["evi_primary_score"].notna(), "iso3"].tolist())
    ranked_by_category = opp_bundle["ranked_by_category"]
    excluded_countries_df = opp_bundle["excluded_countries_df"]

    if "selected_iso3" not in st.session_state or st.session_state["selected_iso3"] not in valid_isos:
        st.session_state["selected_iso3"] = country_codes[0]

    st.title("Resource Contribution & Allocation")
    st.caption("EduRescue — Evidence-Linked Resource Matching & Interactive Africa Allocation Map")

    try:
        solver = detect_available_pulp_solver()
        solver_label = getattr(solver, "name", type(solver).__name__)
        st.sidebar.success(f"Optimiser Ready: `{solver_label}`")
    except RuntimeError as exc:
        st.sidebar.error(f"Solver Unavailable: {exc}")

    # =========================================================================
    # STEP 1 — Enter Available Resources
    # =========================================================================
    st.header("Step 1 — Enter Available Resources")

    active_contribs = load_contribution_registry(PROJECT_ROOT, latest_only=True)
    use_saved_pool = False
    selected_saved_contrib = None

    if active_contribs:
        pool_mode = st.radio(
            "Resource Source",
            options=["Enter Resource Pool", "Use Saved Registry Contribution"],
            horizontal=True,
        )
        use_saved_pool = pool_mode == "Use Saved Registry Contribution"

    if use_saved_pool and active_contribs:
        contrib_lookup = {r["contribution_id"]: r for r in active_contribs}
        chosen_cid = st.selectbox(
            "Saved Contribution",
            options=list(contrib_lookup.keys()),
            format_func=lambda cid: (
                f"{contrib_lookup[cid]['contributor_name']} — "
                f"{contrib_lookup[cid]['resource_type']} "
                f"({contrib_lookup[cid]['quantity']} {contrib_lookup[cid]['unit']}) "
                f"[{contrib_lookup[cid]['record_status']}]"
            ),
        )
        selected_saved_contrib = contrib_lookup[chosen_cid]
        contributor_name = selected_saved_contrib["contributor_name"]
        resource_type = selected_saved_contrib["resource_type"]
        available_qty = float(selected_saved_contrib["quantity"])
        unit = selected_saved_contrib["unit"]
        compatible_category = selected_saved_contrib["compatible_category"]
        avail_date = date.fromisoformat(str(selected_saved_contrib["availability_date"]))
    else:
        s1_col1, s1_col2, s1_col3, s1_col4 = st.columns([1.15, 1.35, 0.95, 0.95])
        contributor_name = s1_col1.text_input(
            "Contributor / Organisation Name",
            value="Education Planning Partner",
        )
        resource_type = s1_col2.selectbox(
            "Resource Type",
            options=list(RESOURCE_CATALOGUE.keys()),
            format_func=lambda r: f"{r} ({RESOURCE_CATALOGUE[r]['unit']})",
        )
        res_spec = RESOURCE_CATALOGUE[resource_type]
        unit = res_spec["unit"]
        compatible_category = res_spec["compatible_category"]

        if res_spec["divisible"]:
            # Continuous decimal support for USD monetary contributions
            available_qty = float(
                s1_col3.number_input(
                    f"Available Quantity ({unit})",
                    min_value=0.01,
                    value=10000.00,
                    step=100.00,
                    format="%.2f",
                )
            )
        else:
            # Whole integer quantities for physical kits, guides, and vouchers
            available_qty = int(
                s1_col3.number_input(
                    f"Available Quantity ({unit})",
                    min_value=1,
                    value=100,
                    step=1,
                    format="%d",
                )
            )

        # Unbounded date input: allows past, today's, and future dates
        avail_date = s1_col4.date_input(
            "Availability Date",
            value=date.today(),
        )

    # =========================================================================
    # STEP 2 — Generate Allocation
    # =========================================================================
    st.divider()
    st.header("Step 2 — Generate Allocation")

    cat_df_preview = ranked_by_category.get(compatible_category, pd.DataFrame())
    max_eligible_in_cat = max(1, int(len(cat_df_preview)))

    s2_col1, s2_col2, s2_col3 = st.columns([1.3, 1.1, 1.0])
    s2_col1.text_input(
        "Compatible Phase 8 Intervention Category",
        value=compatible_category,
        disabled=True,
        help="Matched automatically to the selected resource type. Learning and Gender categories are ranked separately.",
    )
    dist_rule = s2_col2.selectbox(
        "Allocation Method",
        options=[DISTRIBUTION_EQUAL, DISTRIBUTION_SIGNAL_PROP],
        format_func=lambda d: (
            "Equal Allocation (Even Split)"
            if d == DISTRIBUTION_EQUAL
            else "Evidence-Priority Allocation (Signal-Weighted)"
        ),
    )
    count_mode = s2_col3.radio(
        "Eligible Countries to Support",
        options=["Top 5", "Top 10", "Custom"],
        horizontal=True,
    )
    if count_mode == "Top 5":
        top_n_val = 5
    elif count_mode == "Top 10":
        top_n_val = 10
    else:
        top_n_val = int(
            s2_col3.number_input(
                f"Number of Countries (1–{max_eligible_in_cat} eligible)",
                min_value=1,
                max_value=54,
                value=min(4, max_eligible_in_cat),
                step=1,
            )
        )

    with st.expander("Optional Allocation Constraints (Country Cap)", expanded=False):
        use_country_cap = st.checkbox("Set Maximum Allocation Cap per Country", value=False)
        max_country_cap = None
        if use_country_cap:
            if RESOURCE_CATALOGUE[resource_type]["divisible"]:
                max_country_cap = float(
                    st.number_input(
                        f"Max {unit} per Country",
                        min_value=0.01,
                        max_value=float(available_qty),
                        value=max(0.01, round(float(available_qty) / max(1, min(top_n_val, max_eligible_in_cat)), 2)),
                        step=100.00,
                        format="%.2f",
                    )
                )
            else:
                max_country_cap = float(
                    st.number_input(
                        f"Max {unit} per Country",
                        min_value=1,
                        max_value=int(available_qty),
                        value=max(1, int(available_qty) // max(1, min(top_n_val, max_eligible_in_cat))),
                        step=1,
                        format="%d",
                    )
                )

    generate_clicked = st.button("Generate Allocation", type="primary")

    try:
        if use_saved_pool and selected_saved_contrib is not None:
            active_contribution = selected_saved_contrib
        else:
            active_contribution = create_contribution_record(
                contributor_name=contributor_name.strip() or "Education Planning Partner",
                resource_type=resource_type,
                quantity=available_qty,
                availability_date=avail_date.isoformat(),
                provenance_source="Planner scenario entry",
                record_status=CONTRIBUTION_STATUS_HYPOTHETICAL,
                geographic_scope="all_eligible",
                allowed_values=[],
            )
    except ValueError as err:
        st.error(f"Invalid resource entry: {err}")
        st.stop()

    if generate_clicked or "p9_simple_opt_res" not in st.session_state:
        selection_res = match_and_select_top_n_opportunities(
            contribution=active_contribution,
            ranked_by_category=ranked_by_category,
            top_n=top_n_val,
        )
        opt_res = optimize_resource_allocation(
            contribution=active_contribution,
            selected_opportunities_df=selection_res["selected_df"],
            distribution_rule=dist_rule,
            max_country_units=max_country_cap,
        )
        st.session_state["p9_simple_sel_res"] = selection_res
        st.session_state["p9_simple_opt_res"] = opt_res
    else:
        selection_res = match_and_select_top_n_opportunities(
            contribution=active_contribution,
            ranked_by_category=ranked_by_category,
            top_n=top_n_val,
        )
        opt_res = optimize_resource_allocation(
            contribution=active_contribution,
            selected_opportunities_df=selection_res["selected_df"],
            distribution_rule=dist_rule,
            max_country_units=max_country_cap,
        )
        st.session_state["p9_simple_sel_res"] = selection_res
        st.session_state["p9_simple_opt_res"] = opt_res

    map_frame_df = build_country_allocation_map_frame(
        evi_df=evi_df,
        opp_bundle=opp_bundle,
        selection_result=selection_res,
        optimization_result=opt_res,
    )

    # =========================================================================
    # STEP 3 — View Allocation Results
    # =========================================================================
    st.divider()
    st.header("Step 3 — View Allocation Results")
    st.caption(
        "Allocation shares (%) equal `allocated_quantity / original_user_entered_resource_quantity × 100` "
        "for the entered resource pool—not percentages of total national need."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Original Contribution Pool",
        f"{opt_res['supply_quantity']:g} {opt_res['unit']}",
        f"{opt_res['resource_type']} (Avail: {avail_date.isoformat()})",
    )
    k2.metric(
        "Total Allocated",
        f"{opt_res['total_allocated']:g} {opt_res['unit']}",
        f"{fmt_pct_or_na(opt_res['pct_allocated'])} of contribution",
    )
    k3.metric(
        "Unallocated Balance",
        f"{opt_res['unallocated_surplus']:g} {opt_res['unit']}",
        f"{fmt_pct_or_na(opt_res['pct_unallocated'])} unallocated",
    )
    k4.metric(
        "Countries Supported",
        f"{selection_res['selected_count']} / {selection_res['eligible_count']} eligible",
        f"Status: {opt_res['solver_status']}",
    )

    if not opt_res["is_feasible"]:
        st.error(opt_res["summary_message"])

    map_col, detail_col = st.columns([1.55, 1.05])

    with map_col:
        map_view_mode = st.radio(
            "Map View",
            options=[
                "Resource Allocation Map",
                "Allocation Priority and Coverage Map",
                "EVI Vulnerability Map",
            ],
            index=0,
            horizontal=True,
        )
        if map_view_mode == "EVI Vulnerability Map":
            fig_map = build_evi_choropleth(evi_df=evi_df, geojson=geojson, color_mode="score")
            fig_map.update_layout(height=500, clickmode="event+select")
        elif map_view_mode == "Allocation Priority and Coverage Map":
            fig_map = build_allocation_coverage_choropleth(map_df=map_frame_df, geojson=geojson)
        else:
            fig_map = build_resource_allocation_choropleth(map_df=map_frame_df, geojson=geojson)

        map_event = st.plotly_chart(
            fig_map,
            use_container_width=True,
            key="phase9_allocation_map",
            on_select="rerun",
            selection_mode="points",
        )
        click_info = resolve_map_click_selection(
            selection_event=map_event,
            valid_isos=valid_isos,
            scored_isos=scored_isos,
        )
        clicked_iso = click_info["iso3"] if click_info["has_selection"] else None
        if clicked_iso is not None and clicked_iso != st.session_state.get("_p9_last_map_click"):
            st.session_state["_p9_last_map_click"] = clicked_iso
            st.session_state["selected_iso3"] = clicked_iso
        elif clicked_iso is None:
            st.session_state["_p9_last_map_click"] = None

    with detail_col:
        st.subheader("Country Allocation Details")
        country_labels = {
            row["iso3"]: f"{row['country']} ({row['iso3']}) — {row['allocation_coverage_status']}"
            for _, row in map_frame_df.iterrows()
        }
        cur_idx = country_codes.index(st.session_state["selected_iso3"])
        chosen_iso = st.selectbox(
            "Click a country on the map or choose here:",
            options=country_codes,
            index=cur_idx,
            format_func=lambda code: country_labels.get(code, code),
        )
        if chosen_iso != st.session_state["selected_iso3"]:
            st.session_state["selected_iso3"] = chosen_iso

        c_detail = get_country_allocation_details(
            iso3=st.session_state["selected_iso3"],
            evi_df=evi_df,
            opp_bundle=opp_bundle,
            selection_result=selection_res,
            optimization_result=opt_res,
        )

        st.metric(
            "Country & Subregion",
            f"{c_detail['country']} ({c_detail['iso3']})",
            c_detail["subregion"],
        )
        m_a, m_b = st.columns(2)
        m_a.metric("Allocation Status", c_detail["allocation_coverage_status"])
        m_b.metric("Share of Contribution", fmt_pct_or_na(c_detail["allocation_share_pct"]))

        if not c_detail["records"]:
            st.info(
                f"No eligible candidate intervention records exist for {c_detail['country']} ({c_detail['iso3']}) "
                f"under '{compatible_category}'."
            )
        else:
            for rec_item in c_detail["records"]:
                qty_txt = (
                    f"{rec_item['allocated_quantity']:g} {rec_item['unit']} "
                    f"({fmt_pct_or_na(rec_item['allocation_share_pct'])} of contribution)"
                    if pd.notna(rec_item["allocated_quantity"])
                    else "Not allocated in active run (N/A)"
                )
                with st.expander(
                    f"{rec_item['intervention_name']} — Priority Rank #{rec_item['selected_rank']}",
                    expanded=True,
                ):
                    st.write(f"**Allocated Resource:** {rec_item['resource_type']} — **{qty_txt}**")
                    st.write(f"**Allocation Status:** `{rec_item['allocation_status']}`")
                    st.write(f"**Supporting Evidence:** `{rec_item['supporting_indicators']}` ({rec_item['observation_years']})")
                    st.write(f"**Observed Values:** {rec_item['observed_values']}")
                    st.write(f"**Evidence Signal Score:** {rec_item['evidence_signal_score']:.2f}")
                    st.write(f"**EVI Context:** {_fmt_val(rec_item['evi_score_context'], '/100')} ({rec_item['evi_coverage_context']})")
                    st.caption(f"*{rec_item['limitations_and_disclaimer']}*")

    st.subheader("Country Allocation Table")
    alloc_df = opt_res["allocations_df"]
    if alloc_df.empty:
        st.info("No country allocations generated for the current selection.")
    else:
        table_cols = [
            "category_rank",
            "country",
            "iso3",
            "intervention_name",
            "allocated_quantity",
            "unit",
            "allocation_share_pct",
            "evidence_signal_score",
            "observation_years",
            "allocation_status",
        ]
        st.dataframe(
            alloc_df[table_cols].rename(
                columns={
                    "category_rank": "Priority Rank",
                    "country": "Country",
                    "iso3": "ISO3",
                    "intervention_name": "Intervention",
                    "allocated_quantity": "Allocated Quantity",
                    "unit": "Unit",
                    "allocation_share_pct": "Share of Contribution (%)",
                    "evidence_signal_score": "Evidence Signal",
                    "observation_years": "Years",
                    "allocation_status": "Status",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Category-Separated Opportunity Rankings & Excluded Countries", expanded=False):
        for cat_name in VALID_INTERVENTION_CATEGORIES:
            st.markdown(f"**{cat_name}**")
            cdf = ranked_by_category.get(cat_name, pd.DataFrame())
            if not cdf.empty:
                st.dataframe(
                    cdf[
                        [
                            "category_rank",
                            "is_tied_rank",
                            "country",
                            "iso3",
                            "intervention_name",
                            "evidence_signal_score",
                            "evi_primary_score_context",
                            "observation_years",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
        st.markdown("**Countries Excluded from Eligibility**")
        st.dataframe(excluded_countries_df, use_container_width=True, hide_index=True)

    with st.expander("Save Scenario, Export CSV & Confirm Actual Deployment (Optional)", expanded=False):
        exp_col, dep_col = st.columns(2)
        with exp_col:
            if st.button("Save Scenario Snapshot"):
                paths = save_scenario_run(PROJECT_ROOT, opt_res, selection_res)
                st.success(f"Saved `{opt_res['scenario_id']}` to `{paths['proposed_csv_path']}`.")

            if not alloc_df.empty:
                st.download_button(
                    label=f"Download Allocation CSV ({opt_res['scenario_id']})",
                    data=alloc_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{opt_res['scenario_id']}_allocations.csv",
                    mime="text/csv",
                )

            saved_runs = load_saved_scenarios(PROJECT_ROOT)
            if saved_runs:
                scen_map = {s["scenario_id"]: s for s in saved_runs}
                sel_sid = st.selectbox("Saved Scenarios:", options=list(scen_map.keys()))
                s_item = scen_map[sel_sid]
                st.caption(
                    f"`{s_item['scenario_id']}` | {s_item['resource_type']} | "
                    f"Allocated: {s_item['total_allocated']:g}/{s_item['supply_quantity']:g} {s_item['unit']}"
                )

        with dep_col:
            st.markdown("**Confirm Actual Deployment (`proposed` → `confirmed_deployed`)**")
            st.caption(
                "Deployment confirmation is separate from contribution entry and requires a "
                "`verified_actual` contribution plus documented delivery evidence."
            )
            if not alloc_df.empty and opt_res["source_contribution_status"] == CONTRIBUTION_STATUS_VERIFIED:
                with st.form("confirm_deployment_form"):
                    aid = st.selectbox("Allocation ID:", options=alloc_df["allocation_id"].tolist())
                    dep_ev = st.text_input("Deployment Confirmation Evidence")
                    conf_by = st.text_input("Confirmed By")
                    dep_dt = st.date_input("Deployment Date", value=date.today())
                    if st.form_submit_button("Confirm Actual Deployment"):
                        try:
                            rec_dict = alloc_df[alloc_df["allocation_id"] == aid].iloc[0].to_dict()
                            c_rec = confirm_allocation_deployment(
                                project_root=PROJECT_ROOT,
                                allocation_record=rec_dict,
                                deployment_evidence=dep_ev,
                                confirmed_by=conf_by,
                                deployment_date=dep_dt.isoformat(),
                            )
                            st.success(f"Confirmed deployment `{c_rec['allocation_id']}`.")
                        except ValueError as err:
                            st.error(str(err))
            else:
                st.info(
                    "Active scenario uses a `hypothetical_planning` or unverified pool; "
                    "only verified registry contributions can be confirmed as deployed."
                )


if __name__ == "__main__":
    main()