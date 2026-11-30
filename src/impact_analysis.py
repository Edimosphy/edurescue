"""
EduRescue - Phase 10: Impact Estimation & Monitoring Engine
Provides:
  1. Country baseline indicator extraction from Phase 5 `evi_scores.csv` (preserving missing
     values as NaN and never imputing zero).
  2. Deterministic Low, Medium, and High illustrative PROJECTED planning scenarios derived
     strictly from the selected country's actual Phase 9 allocation records within a single
     scenario (never assuming missing ISO3 codes match, never mixing countries or scenarios).
  3. Plotly country comparison charts comparing Baseline vs. Illustrative PROJECTED scenarios.
  4. Three-stream monitoring ledger keeping Proposed Allocations, Confirmed Deployments, and
     Actual Reported Outcomes strictly separated.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.optimizer import (
    ALLOCATION_STATUS_CONFIRMED,
    ALLOCATION_STATUS_PROPOSED,
    load_saved_scenarios,
)
from src.resource_mapping import (
    CATEGORY_GENDER,
    CATEGORY_LEARNING,
    get_allocations_dir,
)


NO_ALLOCATION_MESSAGE = "No allocation available. Complete Phase 9 to view projected impact."

PROJECTION_DISCLAIMER = (
    "ILLUSTRATIVE PROJECTED PLANNING SCENARIO ONLY — Derived from transparent Low/Medium/High "
    "sensitivity assumptions scaled by the selected country's Phase 9 allocation share. "
    "These estimates are NOT actual results and NOT guaranteed educational outcomes."
)

SCENARIO_MULTIPLIERS: Dict[str, Dict[str, Any]] = {
    "Low": {
        "label": "Illustrative PROJECTED Planning Scenario — Low",
        "lays_gain_at_100pct_share": 0.40,
        "gender_gap_reduction_at_100pct": 0.25,
        "assumption_note": "Conservative illustrative PROJECTED planning assumption (Low).",
    },
    "Medium": {
        "label": "Illustrative PROJECTED Planning Scenario — Medium",
        "lays_gain_at_100pct_share": 0.85,
        "gender_gap_reduction_at_100pct": 0.45,
        "assumption_note": "Moderate illustrative PROJECTED planning assumption (Medium).",
    },
    "High": {
        "label": "Illustrative PROJECTED Planning Scenario — High",
        "lays_gain_at_100pct_share": 1.35,
        "gender_gap_reduction_at_100pct": 0.65,
        "assumption_note": "Optimistic illustrative PROJECTED planning assumption (High).",
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_yr(val: Any) -> str:
    if pd.isna(val):
        return "N/A"
    return str(int(float(val)))


def _is_non_empty_value(val: Any) -> bool:
    if val is None or pd.isna(val):
        return False
    return bool(str(val).strip())


def get_country_baseline_indicators(iso3: str, evi_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract a country's existing baseline education indicators from `evi_scores.csv`.
    Preserves missing values as `NaN` (`"N/A (Missing)"` in display rows) and never treats
    missing data as zero.
    """
    iso_clean = str(iso3).strip().upper()
    match = evi_df[evi_df["iso3"] == iso_clean]
    if match.empty:
        raise ValueError(f"ISO3 '{iso_clean}' not found in evi_scores.csv.")

    row = match.iloc[0]
    sample_lays = pd.to_numeric(evi_df["lays"], errors="coerce").dropna()
    lays_min = float(sample_lays.min()) if not sample_lays.empty else 0.0
    lays_max = float(sample_lays.max()) if not sample_lays.empty else 12.0

    rows = [
        {
            "Indicator": "Learning-Adjusted Years of Schooling (LAYS)",
            "Baseline Value": f"{float(row['lays']):.2f} yrs" if pd.notna(row["lays"]) else "N/A (Missing)",
            "Observation Year": _fmt_yr(row["lays_year"]),
            "Status": "Baseline Observed (Provisional Unit)",
        },
        {
            "Indicator": "Learning Vulnerability (Normalised 0–100)",
            "Baseline Value": f"{float(row['learning_vulnerability']):.2f} / 100"
            if pd.notna(row["learning_vulnerability"])
            else "N/A (Missing)",
            "Observation Year": _fmt_yr(row["lays_year"]),
            "Status": "Baseline Derived Index",
        },
        {
            "Indicator": "Gender Inequality Composite Score (0–100)",
            "Baseline Value": f"{float(row['gender_inequality_score']):.2f} / 100"
            if pd.notna(row["gender_inequality_score"])
            else "N/A (Missing)",
            "Observation Year": "Same-year matched",
            "Status": "Baseline Derived Index",
        },
        {
            "Indicator": "Primary Net Enrolment Gap |F - M|",
            "Baseline Value": f"{float(row['gender_primary_abs_gap']):.2f} pts"
            if pd.notna(row["gender_primary_abs_gap"])
            else "N/A (Missing)",
            "Observation Year": _fmt_yr(row["gender_primary_matched_year"]),
            "Status": "Baseline Observed (Provisional Unit)",
        },
        {
            "Indicator": "Secondary Net Enrolment Gap |F - M|",
            "Baseline Value": f"{float(row['gender_secondary_abs_gap']):.2f} pts"
            if pd.notna(row["gender_secondary_abs_gap"])
            else "N/A (Missing)",
            "Observation Year": _fmt_yr(row["gender_secondary_matched_year"]),
            "Status": "Baseline Observed (Provisional Unit)",
        },
        {
            "Indicator": "Tertiary Gross Enrolment Gap |F - M|",
            "Baseline Value": f"{float(row['gender_tertiary_abs_gap']):.2f} pts"
            if pd.notna(row["gender_tertiary_abs_gap"])
            else "N/A (Missing)",
            "Observation Year": _fmt_yr(row["gender_tertiary_matched_year"]),
            "Status": "Baseline Observed (Provisional Unit)",
        },
        {
            "Indicator": "Provisional EVI Score (0–100 Context)",
            "Baseline Value": f"{float(row['evi_primary_score']):.2f} / 100"
            if pd.notna(row["evi_primary_score"])
            else "N/A (Insufficient Data)",
            "Observation Year": f"{_fmt_yr(row['evi_year_min'])}–{_fmt_yr(row['evi_year_max'])}"
            if pd.notna(row["evi_year_min"])
            else "N/A",
            "Status": str(row["evi_coverage_status"]),
        },
    ]

    return {
        "iso3": iso_clean,
        "country": str(row["country"]),
        "subregion": str(row["subregion"]),
        "evi_category": str(row["evi_category"]),
        "evi_coverage_status": str(row["evi_coverage_status"]),
        "primary_dimensions_available": int(row["primary_dimensions_available"]),
        "lays": float(row["lays"]) if pd.notna(row["lays"]) else np.nan,
        "lays_year": _fmt_yr(row["lays_year"]),
        "learning_vulnerability": float(row["learning_vulnerability"])
        if pd.notna(row["learning_vulnerability"])
        else np.nan,
        "gender_inequality_score": float(row["gender_inequality_score"])
        if pd.notna(row["gender_inequality_score"])
        else np.nan,
        "gender_primary_abs_gap": float(row["gender_primary_abs_gap"])
        if pd.notna(row["gender_primary_abs_gap"])
        else np.nan,
        "gender_secondary_abs_gap": float(row["gender_secondary_abs_gap"])
        if pd.notna(row["gender_secondary_abs_gap"])
        else np.nan,
        "gender_tertiary_abs_gap": float(row["gender_tertiary_abs_gap"])
        if pd.notna(row["gender_tertiary_abs_gap"])
        else np.nan,
        "evi_primary_score": float(row["evi_primary_score"])
        if pd.notna(row["evi_primary_score"])
        else np.nan,
        "sample_lays_min": lays_min,
        "sample_lays_max": lays_max,
        "baseline_table_df": pd.DataFrame(rows),
    }


def estimate_country_projected_impact(
    baseline: Dict[str, Any],
    allocation_records: List[Dict[str, Any]],
    target_scenario_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Estimate Low, Medium, and High illustrative PROJECTED planning scenarios for a single
    country using ONLY that country's actual Phase 9 allocation records within a single scenario.

    Safeguards:
      - Strictly excludes any allocation record where `iso3` is missing/blank/NaN or differs
        from `baseline['iso3']` (never assumes missing country codes belong to the selected country).
      - Enforces single-scenario isolation: when `target_scenario_id` is selected (or inferred from
        the first valid record), includes ONLY records whose `scenario_id` is non-missing and
        exactly matches `chosen_scenario_id`. Never includes records with a missing scenario ID.
      - If no positive Phase 9 allocation exists for the selected country, returns
        `has_any_allocation = False` and `status_message = NO_ALLOCATION_MESSAGE`.
      - All outputs are explicitly labelled as illustrative PROJECTED planning scenarios, never
        actual or guaranteed results.
    """
    iso3 = str(baseline["iso3"]).strip().upper()
    country = str(baseline["country"])

    # 1. Strictly filter to records with an explicit, non-missing matching iso3
    country_recs: List[Dict[str, Any]] = []
    for r in allocation_records or []:
        rec_iso_raw = r.get("iso3")
        if not _is_non_empty_value(rec_iso_raw):
            continue
        if str(rec_iso_raw).strip().upper() == iso3:
            country_recs.append(r)

    # 2. Enforce strict single-scenario matching (never include missing scenario_id when scenario is active)
    chosen_scenario_id: Optional[str] = None
    if _is_non_empty_value(target_scenario_id):
        chosen_scenario_id = str(target_scenario_id).strip()
    else:
        for r in country_recs:
            if _is_non_empty_value(r.get("scenario_id")):
                chosen_scenario_id = str(r["scenario_id"]).strip()
                break

    if chosen_scenario_id is not None:
        country_recs = [
            r
            for r in country_recs
            if _is_non_empty_value(r.get("scenario_id"))
            and str(r["scenario_id"]).strip() == chosen_scenario_id
        ]

    # 3. Extract positive allocations in Learning and Gender categories separately
    learn_shares = [
        float(r.get("allocation_share_pct", 0.0))
        for r in country_recs
        if r.get("intervention_category") == CATEGORY_LEARNING
        and pd.notna(r.get("allocated_quantity"))
        and float(r.get("allocated_quantity", 0.0)) > 0.0
    ]
    gender_shares = [
        float(r.get("allocation_share_pct", 0.0))
        for r in country_recs
        if r.get("intervention_category") == CATEGORY_GENDER
        and pd.notna(r.get("allocated_quantity"))
        and float(r.get("allocated_quantity", 0.0)) > 0.0
    ]

    learn_share_pct = min(100.0, sum(learn_shares)) if learn_shares else 0.0
    gender_share_pct = min(100.0, sum(gender_shares)) if gender_shares else 0.0
    has_any_allocation = (learn_share_pct > 0.0) or (gender_share_pct > 0.0)

    if not has_any_allocation:
        return {
            "iso3": iso3,
            "country": country,
            "scenario_id": chosen_scenario_id,
            "has_any_allocation": False,
            "status": "no_allocation",
            "status_message": NO_ALLOCATION_MESSAGE,
            "learning_allocation_share_pct": 0.0,
            "gender_allocation_share_pct": 0.0,
            "projections_df": pd.DataFrame(),
            "disclaimer": PROJECTION_DISCLAIMER,
        }

    base_lays = baseline["lays"]
    base_lv = baseline["learning_vulnerability"]
    base_gi = baseline["gender_inequality_score"]
    lays_min = baseline["sample_lays_min"]
    lays_max = baseline["sample_lays_max"]

    scenario_rows: List[Dict[str, Any]] = []
    for scen_name in ("Low", "Medium", "High"):
        cfg = SCENARIO_MULTIPLIERS[scen_name]

        if pd.notna(base_lays):
            raw_gain = cfg["lays_gain_at_100pct_share"] * (learn_share_pct / 100.0)
            proj_lays = round(min(lays_max, float(base_lays) + raw_gain), 2)
            lays_delta = round(proj_lays - float(base_lays), 2)
            if lays_max > lays_min:
                proj_lv = round(max(0.0, ((lays_max - proj_lays) / (lays_max - lays_min)) * 100.0), 2)
            else:
                proj_lv = float(base_lv) if pd.notna(base_lv) else np.nan
        else:
            proj_lays = np.nan
            lays_delta = np.nan
            proj_lv = np.nan

        if pd.notna(base_gi):
            rel_red = cfg["gender_gap_reduction_at_100pct"] * (gender_share_pct / 100.0)
            proj_gi = round(max(0.0, float(base_gi) * (1.0 - rel_red)), 2)
            gi_delta = round(proj_gi - float(base_gi), 2)
        else:
            proj_gi = np.nan
            gi_delta = np.nan

        scenario_rows.append(
            {
                "Scenario": cfg["label"],
                "Scenario Tier": scen_name,
                "Result Type": "Illustrative PROJECTED Scenario (Not Actual or Guaranteed)",
                "Baseline LAYS (yrs)": round(float(base_lays), 2) if pd.notna(base_lays) else np.nan,
                "PROJECTED LAYS (yrs)": proj_lays,
                "PROJECTED LAYS Change (yrs)": lays_delta,
                "Baseline Learning Vuln (0–100)": round(float(base_lv), 2) if pd.notna(base_lv) else np.nan,
                "PROJECTED Learning Vuln (0–100)": proj_lv,
                "Baseline Gender Ineq (0–100)": round(float(base_gi), 2) if pd.notna(base_gi) else np.nan,
                "PROJECTED Gender Ineq (0–100)": proj_gi,
                "PROJECTED Gender Ineq Change": gi_delta,
                "Assumption Note": cfg["assumption_note"],
            }
        )

    return {
        "iso3": iso3,
        "country": country,
        "scenario_id": chosen_scenario_id,
        "has_any_allocation": True,
        "status": "projected",
        "status_message": (
            f"Generated illustrative PROJECTED planning scenarios (Low / Medium / High) for "
            f"{country} ({iso3})."
        ),
        "learning_allocation_share_pct": round(learn_share_pct, 2),
        "gender_allocation_share_pct": round(gender_share_pct, 2),
        "projections_df": pd.DataFrame(scenario_rows),
        "disclaimer": PROJECTION_DISCLAIMER,
    }


def build_baseline_vs_projected_chart(
    baseline: Dict[str, Any],
    impact_result: Dict[str, Any],
) -> go.Figure:
    """
    Build a grouped bar chart comparing Baseline Indicators against Low, Medium, and High
    illustrative PROJECTED planning scenarios. Returns an annotated empty figure if no
    Phase 9 allocation exists for the country.
    """
    country = baseline["country"]
    iso3 = baseline["iso3"]
    proj_df: pd.DataFrame = impact_result.get("projections_df", pd.DataFrame())

    if not impact_result.get("has_any_allocation") or proj_df.empty:
        fig_empty = go.Figure()
        fig_empty.add_annotation(
            text=NO_ALLOCATION_MESSAGE,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14),
        )
        fig_empty.update_layout(
            title=f"{country} ({iso3}) — Baseline vs. Illustrative PROJECTED Outcomes",
            height=340,
        )
        return fig_empty

    metrics = [
        ("LAYS (Years)", "Baseline LAYS (yrs)", "PROJECTED LAYS (yrs)"),
        ("Learning Vulnerability (0–100)", "Baseline Learning Vuln (0–100)", "PROJECTED Learning Vuln (0–100)"),
        ("Gender Inequality (0–100)", "Baseline Gender Ineq (0–100)", "PROJECTED Gender Ineq (0–100)"),
    ]

    x_labels = [m[0] for m in metrics]
    base_vals = [
        float(proj_df.iloc[0][m[1]]) if pd.notna(proj_df.iloc[0][m[1]]) else None
        for m in metrics
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline (Observed)",
            x=x_labels,
            y=base_vals,
            marker_color="#37474F",
            text=[f"{v:.2f}" if v is not None else "Missing" for v in base_vals],
            textposition="outside",
        )
    )

    tier_colors = {
        "Low": "#81C784",
        "Medium": "#2E7D32",
        "High": "#1B5E20",
    }
    for tier in ("Low", "Medium", "High"):
        t_row = proj_df[proj_df["Scenario Tier"] == tier].iloc[0]
        y_vals = [
            float(t_row[m[2]]) if pd.notna(t_row[m[2]]) else None
            for m in metrics
        ]
        fig.add_trace(
            go.Bar(
                name=f"Illustrative PROJECTED ({tier})",
                x=x_labels,
                y=y_vals,
                marker_color=tier_colors[tier],
                text=[f"{v:.2f} (PROJECTED)" if v is not None else "Missing" for v in y_vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                f"{country} ({iso3}) — Baseline Indicators vs. Illustrative PROJECTED Planning Scenarios<br>"
                "<sup>All estimated bars are illustrative PROJECTED scenarios — NOT actual or guaranteed results</sup>"
            ),
            x=0.01,
            font=dict(size=14),
        ),
        yaxis_title="Indicator Value",
        height=430,
        margin=dict(l=20, r=20, t=65, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="left", x=0.0),
    )
    return fig


def load_monitoring_streams(
    project_root: Path,
    session_allocations_df: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load the three strictly separated Phase 10 monitoring streams without fabricating defaults:
      1. `proposed_df`: Proposed allocations (`allocation_status == 'proposed'`) from saved
         Phase 9 scenario runs plus any active unsaved session Phase 9 run.
      2. `confirmed_df`: Confirmed deployments (`allocation_status == 'confirmed_deployed'`)
         from `data/allocations/confirmed_deployments.csv`.
      3. `actual_outcomes_df`: Actual reported outcomes from `data/allocations/reported_outcomes.csv`
         (recording a verification source documents provenance only and does not imply independent
         third-party verification).
    """
    alloc_dir = get_allocations_dir(project_root)

    # 1. Proposed allocations (saved scenarios + active unsaved Phase 9 session run if present)
    saved_scenarios = load_saved_scenarios(project_root)
    proposed_records: List[Dict[str, Any]] = []
    seen_scenario_ids: set[str] = set()

    for scen in saved_scenarios:
        sid = str(scen.get("scenario_id", ""))
        if sid:
            seen_scenario_ids.add(sid)
        for rec in scen.get("allocations", []):
            if rec.get("allocation_status", ALLOCATION_STATUS_PROPOSED) == ALLOCATION_STATUS_PROPOSED:
                proposed_records.append(rec)

    if session_allocations_df is not None and not session_allocations_df.empty:
        for _, row in session_allocations_df.iterrows():
            r_dict = row.to_dict()
            sid = str(r_dict.get("scenario_id", ""))
            if sid not in seen_scenario_ids:
                r_dict["allocation_status"] = ALLOCATION_STATUS_PROPOSED
                proposed_records.append(r_dict)

    proposed_df = pd.DataFrame(proposed_records) if proposed_records else pd.DataFrame()

    # 2. Confirmed deployments ledger
    deploy_csv = alloc_dir / "confirmed_deployments.csv"
    if deploy_csv.exists():
        dep_raw = pd.read_csv(deploy_csv)
        confirmed_df = dep_raw[dep_raw["allocation_status"] == ALLOCATION_STATUS_CONFIRMED].copy()
    else:
        confirmed_df = pd.DataFrame()

    # 3. Actual reported outcomes ledger
    outcomes_csv = alloc_dir / "reported_outcomes.csv"
    if outcomes_csv.exists():
        actual_outcomes_df = pd.read_csv(outcomes_csv)
    else:
        actual_outcomes_df = pd.DataFrame()

    return {
        "proposed_df": proposed_df,
        "confirmed_df": confirmed_df,
        "actual_outcomes_df": actual_outcomes_df,
    }


def record_actual_reported_outcome(
    project_root: Path,
    confirmed_deployment_id: str,
    iso3: str,
    country: str,
    indicator_measured: str,
    baseline_value: float,
    reported_actual_value: float,
    observation_date: str,
    verification_source: str,
    reported_by: str,
) -> Dict[str, Any]:
    """
    Record an ACTUAL REPORTED post-deployment outcome in `data/allocations/reported_outcomes.csv`.
    Safeguards:
      - Requires an existing `confirmed_deployed` record (`confirmed_deployment_id`) in
        `confirmed_deployments.csv`.
      - Verifies that `iso3` and `country` match the selected confirmed deployment record;
        rejects any mismatch.
      - Validates that `baseline_value` and `reported_actual_value` are finite numbers
        (rejects NaN, +inf, -inf, booleans, and non-numeric values).
      - Tags `outcome_status = 'actual_reported_outcome'` (recording a source reference does
        not mean independent third-party verification has occurred).
    """
    deploy_csv = get_allocations_dir(project_root) / "confirmed_deployments.csv"
    if not deploy_csv.exists():
        raise ValueError(
            "No confirmed deployments exist yet. Actual reported outcomes can only be recorded after an "
            "allocation is confirmed as 'confirmed_deployed'."
        )

    dep_df = pd.read_csv(deploy_csv)
    matched_dep = dep_df[
        (dep_df["allocation_id"].astype(str) == str(confirmed_deployment_id).strip())
        & (dep_df["allocation_status"] == ALLOCATION_STATUS_CONFIRMED)
    ]
    if matched_dep.empty:
        raise ValueError(
            f"Confirmed deployment '{confirmed_deployment_id}' not found in confirmed_deployments.csv."
        )

    dep_row = matched_dep.iloc[0]
    dep_iso3 = str(dep_row["iso3"]).strip().upper()
    dep_country = str(dep_row["country"]).strip()

    supplied_iso3 = str(iso3).strip().upper() if _is_non_empty_value(iso3) else ""
    supplied_country = str(country).strip() if _is_non_empty_value(country) else ""

    if supplied_iso3 != dep_iso3:
        raise ValueError(
            f"Country ISO3 mismatch: supplied '{supplied_iso3}' does not match confirmed deployment "
            f"ISO3 '{dep_iso3}' for deployment '{confirmed_deployment_id}'."
        )
    if supplied_country.casefold() != dep_country.casefold():
        raise ValueError(
            f"Country name mismatch: supplied '{supplied_country}' does not match confirmed deployment "
            f"country '{dep_country}' for deployment '{confirmed_deployment_id}'."
        )

    if not _is_non_empty_value(indicator_measured):
        raise ValueError("indicator_measured is required.")
    if not _is_non_empty_value(verification_source):
        raise ValueError("verification_source is required to log an actual reported outcome.")
    if not _is_non_empty_value(reported_by):
        raise ValueError("reported_by is required to log an actual reported outcome.")
    if not _is_non_empty_value(observation_date):
        raise ValueError("observation_date is required.")

    if isinstance(baseline_value, bool) or isinstance(reported_actual_value, bool):
        raise ValueError("baseline_value and reported_actual_value must be finite numbers, not booleans.")

    try:
        base_f = float(baseline_value)
        act_f = float(reported_actual_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("baseline_value and reported_actual_value must be valid finite numbers.") from exc

    if not math.isfinite(base_f) or not math.isfinite(act_f):
        raise ValueError("baseline_value and reported_actual_value must be finite numbers (NaN/infinity rejected).")

    rec = {
        "outcome_id": f"OUTCOME-{uuid.uuid4().hex[:10].upper()}",
        "recorded_at_utc": _utc_now_iso(),
        "outcome_status": "actual_reported_outcome",
        "confirmed_deployment_id": str(confirmed_deployment_id).strip(),
        "iso3": dep_iso3,
        "country": dep_country,
        "indicator_measured": str(indicator_measured).strip(),
        "baseline_value": round(base_f, 4),
        "reported_actual_value": round(act_f, 4),
        "observed_change": round(act_f - base_f, 4),
        "observation_date": str(observation_date).strip(),
        "verification_source": str(verification_source).strip(),
        "reported_by": str(reported_by).strip(),
    }

    outcomes_csv = get_allocations_dir(project_root) / "reported_outcomes.csv"
    new_df = pd.DataFrame([rec])
    if outcomes_csv.exists():
        existing_df = pd.read_csv(outcomes_csv)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(outcomes_csv, index=False)
    return rec