"""
EduRescue - Phase 8: Evidence-Linked Intervention Recommendations Page
Supports both interactive Africa map click selection (`clickmode="event+select"`) and
dropdown country selection, synchronised via st.session_state["selected_iso3"] with app.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from src.country_analysis import get_unmapped_country_profile, load_country_analysis_data
from src.interventions import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    generate_country_recommendations,
    resolve_map_click_selection,
)
from src.visualizations import build_evi_choropleth

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


st.set_page_config(
    page_title="Intervention Recommendations — EduRescue",
    page_icon="🧭",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_phase8_resources() -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    data = load_country_analysis_data(PROJECT_ROOT)
    geo_path = RAW_DIR / "custom_geo.json"
    if not geo_path.exists():
        raise FileNotFoundError(f"GeoJSON file not found: {geo_path}")
    with geo_path.open("r", encoding="utf-8") as f:
        geojson = json.load(f)
    return data, geojson


def _fmt_score(val: Any, suffix: str = "") -> str:
    if pd.isna(val):
        return "N/A (Missing)"
    return f"{float(val):.2f}{suffix}"


def main() -> None:
    try:
        data, geojson = _load_phase8_resources()
    except FileNotFoundError as exc:
        st.error(f"Missing required project dataset: {exc}")
        st.stop()

    evi_df = data["evi"]
    country_codes = evi_df["iso3"].tolist()
    valid_isos = set(country_codes)
    scored_isos = set(evi_df.loc[evi_df["evi_primary_score"].notna(), "iso3"].tolist())

    if "selected_iso3" not in st.session_state or st.session_state["selected_iso3"] not in valid_isos:
        st.session_state["selected_iso3"] = country_codes[0]

    st.title("Evidence-Linked Intervention Recommendations")
    st.caption("EduRescue — Deterministic, Traceable Candidate Interventions Grounded in Country Data")

    st.warning(
        "**Decision-Support Notice:** Outputs distinguish clearly between **observed evidence signals**, "
        "**candidate interventions requiring local validation**, and **contextual / assessment-only indicators**. "
        "Dominant EVI dimension status is descriptive only and never triggers programmes on its own, "
        "cross-country comparisons require contemporaneous peers (±5 yrs, leave-one-out), and underlying "
        "registry units carry `PROVISIONAL` status."
    )

    # Interactive Map Click + Synchronised Dropdown Selector
    map_col, ctrl_col = st.columns([1.5, 1.0])

    with map_col:
        st.markdown("**Click any country on the map below to load its evidence and candidate interventions:**")
        fig_map = build_evi_choropleth(evi_df=evi_df, geojson=geojson, color_mode="score")
        fig_map.update_layout(
            height=450,
            clickmode="event+select",
        )
        map_event = st.plotly_chart(
            fig_map,
            use_container_width=True,
            key="phase8_interventions_map",
            on_select="rerun",
            selection_mode="points",
        )

        click_info = resolve_map_click_selection(
            selection_event=map_event,
            valid_isos=valid_isos,
            scored_isos=scored_isos,
        )
        clicked_iso = click_info["iso3"] if click_info["has_selection"] else None
        if clicked_iso is not None and clicked_iso != st.session_state.get("_p8_last_map_click"):
            st.session_state["_p8_last_map_click"] = clicked_iso
            st.session_state["selected_iso3"] = clicked_iso
        elif clicked_iso is None:
            st.session_state["_p8_last_map_click"] = None

    with ctrl_col:
        st.markdown("**Country Selection (Synchronised with Map & Main Dashboard)**")
        country_labels = {
            row["iso3"]: f"{row['country']} ({row['iso3']}) — {row['evi_category']}"
            for _, row in evi_df.iterrows()
        }
        current_idx = country_codes.index(st.session_state["selected_iso3"])
        chosen_iso = st.selectbox(
            "Selected African country / territory:",
            options=country_codes,
            index=current_idx,
            format_func=lambda code: country_labels.get(code, code),
        )
        if chosen_iso != st.session_state["selected_iso3"]:
            st.session_state["selected_iso3"] = chosen_iso

        rec_bundle = generate_country_recommendations(
            iso3=st.session_state["selected_iso3"],
            data=data,
        )

        st.metric(
            "Selected Country",
            f"{rec_bundle['country']} ({rec_bundle['iso3']})",
            f"{rec_bundle['subregion']} | {rec_bundle['feature_type']}",
        )
        st.metric(
            "Provisional EVI Score",
            _fmt_score(rec_bundle["evi_primary_score"], " / 100"),
            rec_bundle["evi_category"],
        )
        st.metric(
            "EVI Coverage & Candidate Count",
            f"{rec_bundle['primary_dimensions_available']} / 2 dimensions",
            f"{len(rec_bundle['recommendations'])} candidate intervention(s)",
        )

    st.divider()

    # Section 1: Observed Evidence Signals
    st.subheader(f"1. Observed Evidence Signals — {rec_bundle['country']} ({rec_bundle['iso3']})")

    if rec_bundle["status"] == "insufficient_evidence":
        st.error(f"**{INSUFFICIENT_EVIDENCE_MESSAGE}**")
        st.write(
            f"{rec_bundle['country']} ({rec_bundle['iso3']}, {rec_bundle['feature_type']}) has 0 of 2 "
            "primary EVI dimensions available in the supplied datasets. Missing data are never treated "
            "as zero, so no country-specific recommendations or signals are fabricated."
        )
    else:
        if rec_bundle["observed_evidence_signals"]:
            st.dataframe(
                pd.DataFrame(rec_bundle["observed_evidence_signals"]),
                use_container_width=True,
                hide_index=True,
            )

        # Section 2: Candidate Interventions Requiring Local Validation
        st.subheader("2. Candidate Interventions Requiring Local Validation")
        if not rec_bundle["recommendations"]:
            st.info(rec_bundle["status_message"])
        else:
            st.success(rec_bundle["status_message"])
            for idx, rec in enumerate(rec_bundle["recommendations"], start=1):
                years_str = ", ".join(str(y) for y in rec["observation_years"]) if rec["observation_years"] else "N/A"
                sig_str = (
                    f"{rec['evidence_signal_score']:.2f}/100"
                    if rec["evidence_signal_score"] is not None
                    else "Unscored (Contextual)"
                )
                with st.expander(
                    f"{idx}. {rec['intervention_name']}  |  {rec['evidence_strength_label']}  |  "
                    f"Relative Signal: {sig_str}",
                    expanded=True,
                ):
                    c1, c2 = st.columns([1.2, 1.0])
                    with c1:
                        st.markdown(f"**Category:** {rec['intervention_category']}")
                        st.markdown(f"**Rationale:** {rec['rationale']}")
                        st.markdown(f"**Why Relevant:** {rec['why_relevant']}")
                        st.markdown(f"**Implementation Preconditions:** {rec['implementation_preconditions']}")
                        st.markdown(f"**Local Validation Checks:** {rec['local_validation_checks']}")
                    with c2:
                        st.markdown(f"**Supporting Indicator(s):** `{', '.join(rec['supporting_indicators'])}`")
                        st.markdown(f"**Observed Value(s):** {rec['observed_values']}")
                        st.markdown(f"**Observation Year(s):** {years_str}")
                        st.markdown(f"**Evidence Classification:** {rec['evidence_classification']}")
                        st.markdown(f"**Evidence Signal Formula:** {rec['evidence_signal_formula']}")
                        st.markdown(f"**Missing Information:** {rec['missing_information']}")

                    st.markdown("**Suggested Measurable Monitoring Outcomes:**")
                    for m_item in rec["suggested_monitoring_outcomes"]:
                        st.markdown(f"- {m_item}")

                    st.caption(f"*{rec['disclaimer']}*")

        # Section 3: Local Assessment / Investigation Options & Contextual Indicators
        st.subheader("3. Local Assessment / Investigation Options & Contextual Indicators")
        col_ctx, col_ass = st.columns(2)
        with col_ctx:
            st.markdown("**Contextual & Sensitivity-Only Indicators (Cannot Alone Establish Priority)**")
            if rec_bundle["contextual_indicators"]:
                st.dataframe(
                    pd.DataFrame(rec_bundle["contextual_indicators"]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No contextual or provisional sensitivity indicators available for this country.")

        with col_ass:
            st.markdown("**Recommended Local Assessment & Diagnostic Options**")
            if rec_bundle["assessment_investigation_options"]:
                st.dataframe(
                    pd.DataFrame(rec_bundle["assessment_investigation_options"]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No additional diagnostic options generated.")

    # Non-Triggered Observations & Unmeasured Dimensions
    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander("Indicators Not Triggering Recommendations & Quarantined Data", expanded=False):
            for note in rec_bundle["non_triggered_observations"]:
                st.write(f"- {note}")
            st.info(rec_bundle["quarantined_notice"])

    with col_b:
        with st.expander("Conditional Assessment Options (Unmeasured Dimensions)", expanded=False):
            st.dataframe(
                pd.DataFrame(rec_bundle["unmeasured_conditional_options"]),
                use_container_width=True,
                hide_index=True,
            )

    # Unmapped Island States Disclosure (MUS & SYC)
    with st.expander("Unmapped Island States (Mauritius & Seychelles — No Map Polygon)", expanded=False):
        unmapped_df = data["unmapped"]
        u_isos = sorted(unmapped_df["iso3"].dropna().unique().tolist())
        sel_u = st.selectbox(
            "Inspect unmapped island observations:",
            options=u_isos,
            format_func=lambda code: f"{unmapped_df[unmapped_df['iso3'] == code].iloc[0]['country']} ({code})",
        )
        u_prof = get_unmapped_country_profile(sel_u, unmapped_df, data["registry"])
        st.warning(
            f"{u_prof['limitation_note']} Because {u_prof['country']} is excluded from the mapped EVI "
            "table, automated map-based EVI recommendations are not generated; raw observations are listed below."
        )
        st.dataframe(u_prof["indicator_summary_df"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()