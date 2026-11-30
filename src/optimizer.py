"""
EduRescue - Phase 9: Transparent PuLP Resource Allocation Optimiser & Africa Map Builders
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pulp

from src.resource_mapping import (
    CONTRIBUTION_STATUS_VERIFIED,
    MAP_COVERAGE_STATUSES,
    fmt_pct_or_na,
    get_allocations_dir,
)
from src.visualizations import LAT_RANGE, LON_RANGE


ALLOCATION_STATUS_PROPOSED = "proposed"
ALLOCATION_STATUS_CONFIRMED = "confirmed_deployed"

DISTRIBUTION_EQUAL = "equal_split"
DISTRIBUTION_SIGNAL_PROP = "signal_proportional"

ALLOCATION_DISCLAIMER = (
    "Proposed distribution of planning resources across selected Top-N opportunities; "
    "allocation_share_pct represents share of user-entered pool, NOT percentage of national need met."
)

COVERAGE_STATUS_COLORS: Dict[str, str] = {
    "Selected & Funded": "#1B5E20",
    "Selected but Unfunded": "#F57C00",
    "Eligible (Not Selected)": "#42A5F5",
    "Excluded (Insufficient Evidence)": "#9E9E9E",
    "Excluded by Active Filters": "#E0E0E0",
    "No Eligible Recommendation": "#CFD8DC",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_nonneg_var(name: str, cat: str) -> pulp.LpVariable:
    """Create a non-negative PuLP variable."""
    return pulp.LpVariable(name, lowBound=0, cat=cat)


def detect_available_pulp_solver(preferred_solver: Optional[str] = None) -> pulp.LpSolver:
    """Detect an available PuLP solver backend at runtime (e.g. HiGHS or PULP_CBC_CMD)."""
    available = pulp.listSolvers(onlyAvailable=True)
    if not available:
        raise RuntimeError(
            "No available PuLP LP/MIP solver backend detected on this system "
            "(pulp.listSolvers(onlyAvailable=True) returned empty)."
        )

    if preferred_solver is not None:
        if preferred_solver not in available:
            raise RuntimeError(
                f"Requested PuLP solver '{preferred_solver}' is not available. "
                f"Available solvers: {available}"
            )
        return pulp.getSolver(preferred_solver, msg=False)

    if "PULP_CBC_CMD" in available:
        return pulp.getSolver("PULP_CBC_CMD", msg=False)

    return pulp.getSolver(available[0], msg=False)


def validate_allocation_constraints(
    allocations_df: pd.DataFrame,
    supply_quantity: float,
    unallocated_surplus: float,
    divisible: bool,
    planning_limits: Optional[Dict[str, float]] = None,
    max_country_units: Optional[float] = None,
    min_opportunity_units: Optional[float] = None,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """Independently verify supply balance, integrality, limits, caps, and floors."""
    violations: List[str] = []

    total_alloc = 0.0 if allocations_df.empty else float(allocations_df["allocated_quantity"].sum())

    if total_alloc < -tol or unallocated_surplus < -tol:
        violations.append("Negative allocation or negative unallocated surplus detected.")

    balance_tol = max(float(tol), abs(float(supply_quantity)) * 1e-8)

    if abs((total_alloc + unallocated_surplus) - float(supply_quantity)) > balance_tol:
        violations.append(
            f"Supply balance mismatch: allocated ({total_alloc}) + surplus ({unallocated_surplus}) "
            f"!= supply ({supply_quantity})."
        )

    if not allocations_df.empty:
        for _, row in allocations_df.iterrows():
            qty = float(row["allocated_quantity"])
            opp_id = str(row["opportunity_id"])
            if qty < -tol:
                violations.append(f"Negative quantity {qty} on {opp_id}.")
            if not divisible and abs(qty - round(qty)) > tol:
                violations.append(f"Non-integer allocation {qty} for discrete resource on {opp_id}.")
            if planning_limits and opp_id in planning_limits:
                lim = float(planning_limits[opp_id])
                if qty > lim + tol:
                    violations.append(f"Allocation {qty} exceeds planning limit {lim} on {opp_id}.")
            if min_opportunity_units is not None and qty < float(min_opportunity_units) - tol:
                violations.append(
                    f"Allocation {qty} violates minimum floor {min_opportunity_units} on {opp_id}."
                )

        if max_country_units is not None:
            by_country = allocations_df.groupby("iso3")["allocated_quantity"].sum()
            for iso, c_sum in by_country.items():
                if float(c_sum) > float(max_country_units) + tol:
                    violations.append(
                        f"Country {iso} total allocation {c_sum} exceeds country cap {max_country_units}."
                    )

    return {
        "is_valid": len(violations) == 0,
        "violations": violations,
        "total_allocated": round(total_alloc, 4),
        "unallocated_surplus": round(float(unallocated_surplus), 4),
    }


def optimize_resource_allocation(
    contribution: Dict[str, Any],
    selected_opportunities_df: pd.DataFrame,
    distribution_rule: str = DISTRIBUTION_EQUAL,
    planning_limits: Optional[Dict[str, float]] = None,
    max_country_units: Optional[float] = None,
    min_opportunity_units: Optional[float] = None,
    preferred_solver: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Solve a resource-specific PuLP optimisation model and compute:
      allocation_share_pct = allocated_quantity / original_user_entered_resource_quantity * 100
    """
    if distribution_rule not in {DISTRIBUTION_EQUAL, DISTRIBUTION_SIGNAL_PROP}:
        raise ValueError(
            f"Invalid distribution_rule '{distribution_rule}'. Expected "
            f"'{DISTRIBUTION_EQUAL}' or '{DISTRIBUTION_SIGNAL_PROP}'."
        )

    solver = detect_available_pulp_solver(preferred_solver=preferred_solver)
    solver_name = getattr(solver, "name", None) or type(solver).__name__

    supply_q = float(contribution["quantity"])
    divisible = bool(contribution["divisible"])
    unit = str(contribution["unit"])
    var_cat = pulp.LpContinuous if divisible else pulp.LpInteger

    scenario_id = f"SCEN-{uuid.uuid4().hex[:10].upper()}"
    run_ts = _utc_now_iso()

    if selected_opportunities_df.empty:
        return {
            "scenario_id": scenario_id,
            "run_timestamp_utc": run_ts,
            "contribution_id": contribution["contribution_id"],
            "source_contribution_status": contribution["record_status"],
            "resource_type": contribution["resource_type"],
            "compatible_category": contribution["compatible_category"],
            "unit": unit,
            "divisible": divisible,
            "supply_quantity": supply_q,
            "solver_name": solver_name,
            "solver_status": "No Eligible Opportunities",
            "is_feasible": True,
            "optimization_mode": "none",
            "distribution_rule": distribution_rule,
            "optional_constraints": {
                "planning_limits": planning_limits or {},
                "max_country_units": max_country_units,
                "min_opportunity_units": min_opportunity_units,
            },
            "total_allocated": 0.0,
            "unallocated_surplus": supply_q,
            "pct_allocated": 0.0 if supply_q > 0 else np.nan,
            "pct_unallocated": 100.0 if supply_q > 0 else np.nan,
            "allocations_df": pd.DataFrame(),
            "constraint_validation": {
                "is_valid": True,
                "violations": [],
                "total_allocated": 0.0,
                "unallocated_surplus": supply_q,
            },
            "summary_message": "No eligible opportunities were selected; entire supply remains unallocated.",
        }

    opps = selected_opportunities_df.reset_index(drop=True).copy()
    k_count = len(opps)
    opp_ids = opps["opportunity_id"].tolist()

    if max_country_units is not None and float(max_country_units) < 0:
        raise ValueError("max_country_units cannot be negative.")
    if min_opportunity_units is not None and float(min_opportunity_units) < 0:
        raise ValueError("min_opportunity_units cannot be negative.")
    if planning_limits:
        for oid, lim in planning_limits.items():
            if float(lim) < 0:
                raise ValueError(f"Planning limit for '{oid}' cannot be negative.")

    def _add_common_constraints(
        prob: pulp.LpProblem,
        x_vars: Dict[str, pulp.LpVariable],
        u_var: pulp.LpVariable,
    ) -> None:
        prob += (pulp.lpSum([x_vars[oid] for oid in opp_ids]) + u_var == supply_q, "Supply_Balance")

        if planning_limits:
            for oid in opp_ids:
                if oid in planning_limits:
                    prob += (
                        x_vars[oid] <= float(planning_limits[oid]),
                        f"Planning_Limit_{oid}",
                    )

        if min_opportunity_units is not None:
            for oid in opp_ids:
                prob += (
                    x_vars[oid] >= float(min_opportunity_units),
                    f"Min_Floor_{oid}",
                )

        if max_country_units is not None:
            for iso, grp in opps.groupby("iso3"):
                c_oids = grp["opportunity_id"].tolist()
                prob += (
                    pulp.lpSum([x_vars[oid] for oid in c_oids]) <= float(max_country_units),
                    f"Country_Cap_{iso}",
                )

    # -------------------------------------------------------------------------
    # MODE A: Bounded Priority Allocation (Planner-Assumed Limits Supplied)
    # -------------------------------------------------------------------------
    if planning_limits and any(oid in planning_limits for oid in opp_ids):
        mode_label = "Mode A: Bounded Priority Allocation (Planner-Assumed Limits Applied)"
        prob_a = pulp.LpProblem(f"EduRescue_ModeA_{scenario_id}", pulp.LpMaximize)
        x_vars = {
            oid: _make_nonneg_var(f"x_{idx}", var_cat)
            for idx, oid in enumerate(opp_ids)
        }
        u_var = _make_nonneg_var("unallocated_surplus", var_cat)

        _add_common_constraints(prob_a, x_vars, u_var)

        signals = {
            row["opportunity_id"]: max(float(row["evidence_signal_score"]), 1e-6)
            for _, row in opps.iterrows()
        }
        prob_a += (
            pulp.lpSum([signals[oid] * x_vars[oid] for oid in opp_ids]),
            "Bounded_Signal_Priority_Objective",
        )
        prob_a.solve(solver)
        status_str = pulp.LpStatus[prob_a.status]

        if status_str != "Optimal":
            return {
                "scenario_id": scenario_id,
                "run_timestamp_utc": run_ts,
                "contribution_id": contribution["contribution_id"],
                "source_contribution_status": contribution["record_status"],
                "resource_type": contribution["resource_type"],
                "compatible_category": contribution["compatible_category"],
                "unit": unit,
                "divisible": divisible,
                "supply_quantity": supply_q,
                "solver_name": solver_name,
                "solver_status": status_str,
                "is_feasible": False,
                "optimization_mode": mode_label,
                "distribution_rule": "bounded_priority",
                "optional_constraints": {
                    "planning_limits": planning_limits or {},
                    "max_country_units": max_country_units,
                    "min_opportunity_units": min_opportunity_units,
                },
                "total_allocated": 0.0,
                "unallocated_surplus": supply_q,
                "pct_allocated": 0.0 if supply_q > 0 else np.nan,
                "pct_unallocated": 100.0 if supply_q > 0 else np.nan,
                "allocations_df": pd.DataFrame(),
                "constraint_validation": {
                    "is_valid": False,
                    "violations": [f"Model status is '{status_str}'. Check minimum floors vs. supply/caps."],
                    "total_allocated": 0.0,
                    "unallocated_surplus": supply_q,
                },
                "summary_message": (
                    f"Optimisation returned '{status_str}'. No allocation was generated; review constraints."
                ),
            }

        alloc_vals = {
            oid: int(round(pulp.value(x_vars[oid]))) if not divisible else round(float(pulp.value(x_vars[oid])), 4)
            for oid in opp_ids
        }
        surplus_val = (
            int(round(pulp.value(u_var))) if not divisible else round(float(pulp.value(u_var)), 4)
        )
        target_vals = {
            oid: float(planning_limits[oid]) if oid in planning_limits else np.nan
            for oid in opp_ids
        }

    # -------------------------------------------------------------------------
    # MODE B: Two-Stage Target Distribution (Equal Split or Signal-Proportional)
    # -------------------------------------------------------------------------
    else:
        mode_label = f"Mode B: Two-Stage Target Distribution ({distribution_rule})"

        # Stage 1: Maximise total allocated units subject to all constraints
        prob_s1 = pulp.LpProblem(f"EduRescue_Stage1_{scenario_id}", pulp.LpMaximize)
        x_s1 = {
            oid: _make_nonneg_var(f"x1_{idx}", var_cat)
            for idx, oid in enumerate(opp_ids)
        }
        u_s1 = _make_nonneg_var("u1_surplus", var_cat)
        _add_common_constraints(prob_s1, x_s1, u_s1)
        prob_s1 += (pulp.lpSum([x_s1[oid] for oid in opp_ids]), "Stage1_Max_Total_Allocation")
        prob_s1.solve(solver)
        s1_status = pulp.LpStatus[prob_s1.status]

        if s1_status != "Optimal":
            return {
                "scenario_id": scenario_id,
                "run_timestamp_utc": run_ts,
                "contribution_id": contribution["contribution_id"],
                "source_contribution_status": contribution["record_status"],
                "resource_type": contribution["resource_type"],
                "compatible_category": contribution["compatible_category"],
                "unit": unit,
                "divisible": divisible,
                "supply_quantity": supply_q,
                "solver_name": solver_name,
                "solver_status": s1_status,
                "is_feasible": False,
                "optimization_mode": mode_label,
                "distribution_rule": distribution_rule,
                "optional_constraints": {
                    "planning_limits": planning_limits or {},
                    "max_country_units": max_country_units,
                    "min_opportunity_units": min_opportunity_units,
                },
                "total_allocated": 0.0,
                "unallocated_surplus": supply_q,
                "pct_allocated": 0.0 if supply_q > 0 else np.nan,
                "pct_unallocated": 100.0 if supply_q > 0 else np.nan,
                "allocations_df": pd.DataFrame(),
                "constraint_validation": {
                    "is_valid": False,
                    "violations": [f"Stage 1 model status is '{s1_status}'. Check minimum floors vs. supply/caps."],
                    "total_allocated": 0.0,
                    "unallocated_surplus": supply_q,
                },
                "summary_message": (
                    f"Stage 1 optimisation returned '{s1_status}'. Constraints are mutually infeasible."
                ),
            }

        max_feasible_alloc = float(sum(pulp.value(x_s1[oid]) for oid in opp_ids))
        if not divisible:
            max_feasible_alloc = float(round(max_feasible_alloc))

        if distribution_rule == DISTRIBUTION_EQUAL:
            shares = {oid: 1.0 / k_count for oid in opp_ids}
        else:
            raw_sigs = {
                row["opportunity_id"]: max(float(row["evidence_signal_score"]), 0.0)
                for _, row in opps.iterrows()
            }
            sig_sum = sum(raw_sigs.values())
            shares = (
                {oid: raw_sigs[oid] / sig_sum for oid in opp_ids}
                if sig_sum > 0
                else {oid: 1.0 / k_count for oid in opp_ids}
            )

        target_vals = {oid: round(shares[oid] * max_feasible_alloc, 4) for oid in opp_ids}

        # Stage 2: Fix total allocation == max_feasible_alloc and minimise L1 deviation from target
        prob_s2 = pulp.LpProblem(f"EduRescue_Stage2_{scenario_id}", pulp.LpMinimize)
        x_s2 = {
            oid: _make_nonneg_var(f"x2_{idx}", var_cat)
            for idx, oid in enumerate(opp_ids)
        }
        u_s2 = _make_nonneg_var("u2_surplus", var_cat)
        d_pos = {
            oid: _make_nonneg_var(f"dpos_{idx}", pulp.LpContinuous)
            for idx, oid in enumerate(opp_ids)
        }
        d_neg = {
            oid: _make_nonneg_var(f"dneg_{idx}", pulp.LpContinuous)
            for idx, oid in enumerate(opp_ids)
        }

        _add_common_constraints(prob_s2, x_s2, u_s2)
        prob_s2 += (
            pulp.lpSum([x_s2[oid] for oid in opp_ids]) == max_feasible_alloc,
            "Stage2_Fix_Max_Feasible_Allocation",
        )

        for oid in opp_ids:
            prob_s2 += (
                x_s2[oid] - target_vals[oid] == d_pos[oid] - d_neg[oid],
                f"Target_Deviation_{oid}",
            )

        prob_s2 += (
            pulp.lpSum([d_pos[oid] + d_neg[oid] for oid in opp_ids]),
            "Stage2_Minimise_L1_Target_Deviation",
        )
        prob_s2.solve(solver)
        status_str = pulp.LpStatus[prob_s2.status]

        if status_str != "Optimal":
            raise RuntimeError(f"Unexpected Stage 2 solver status '{status_str}' after feasible Stage 1.")

        alloc_vals = {
            oid: int(round(pulp.value(x_s2[oid]))) if not divisible else round(float(pulp.value(x_s2[oid])), 4)
            for oid in opp_ids
        }
        surplus_val = (
            int(round(pulp.value(u_s2))) if not divisible else round(float(pulp.value(u_s2)), 4)
        )

    out_rows: List[Dict[str, Any]] = []
    for _, row in opps.iterrows():
        oid = row["opportunity_id"]
        qty = alloc_vals[oid]
        qty_f = float(qty)
        tgt = target_vals[oid]
        rounding_diff = round(qty_f - float(tgt), 4) if pd.notna(tgt) else np.nan
        alloc_share_pct = (
            round((qty_f / supply_q) * 100.0, 2)
            if supply_q > 0.0
            else np.nan
        )
        out_rows.append(
            {
                "allocation_id": f"ALLOC-{uuid.uuid4().hex[:10].upper()}",
                "supersedes_allocation_id": None,
                "is_latest_version": True,
                "scenario_id": scenario_id,
                "run_timestamp_utc": run_ts,
                "allocation_status": ALLOCATION_STATUS_PROPOSED,
                "source_contribution_id": contribution["contribution_id"],
                "source_contribution_status": contribution["record_status"],
                "contributor_name": contribution["contributor_name"],
                "resource_type": contribution["resource_type"],
                "opportunity_id": oid,
                "iso3": row["iso3"],
                "country": row["country"],
                "subregion": row["subregion"],
                "intervention_name": row["intervention_name"],
                "intervention_category": row["intervention_category"],
                "category_rank": int(row["category_rank"]),
                "is_tied_rank": bool(row["is_tied_rank"]),
                "allocated_quantity": qty,
                "allocation_share_pct": alloc_share_pct,
                "target_reference_quantity": tgt,
                "rounding_diff_from_target": rounding_diff,
                "unit": unit,
                "evidence_signal_score": float(row["evidence_signal_score"]),
                "primary_dimensions_available": int(row["primary_dimensions_available"]),
                "evi_primary_score_context": row["evi_primary_score_context"],
                "supporting_indicators": row["supporting_indicators"],
                "observed_values": row.get("observed_values", ""),
                "observation_years": row["observation_years"],
                "evidence_strength_label": row.get("evidence_strength_label", ""),
                "deployment_evidence": "",
                "confirmed_by": None,
                "confirmed_at_utc": None,
                "deployment_date": None,
                "disclaimer": ALLOCATION_DISCLAIMER,
            }
        )

    alloc_df = pd.DataFrame(out_rows)
    validation = validate_allocation_constraints(
        allocations_df=alloc_df,
        supply_quantity=supply_q,
        unallocated_surplus=float(surplus_val),
        divisible=divisible,
        planning_limits=planning_limits,
        max_country_units=max_country_units,
        min_opportunity_units=min_opportunity_units,
    )
    if not validation["is_valid"]:
        raise RuntimeError(f"Post-solve constraint validation failed: {validation['violations']}")

    total_alloc_final = validation["total_allocated"]
    pct_alloc = round((total_alloc_final / supply_q) * 100.0, 2) if supply_q > 0 else np.nan
    pct_unalloc = round((validation["unallocated_surplus"] / supply_q) * 100.0, 2) if supply_q > 0 else np.nan

    return {
        "scenario_id": scenario_id,
        "run_timestamp_utc": run_ts,
        "contribution_id": contribution["contribution_id"],
        "source_contribution_status": contribution["record_status"],
        "resource_type": contribution["resource_type"],
        "compatible_category": contribution["compatible_category"],
        "unit": unit,
        "divisible": divisible,
        "supply_quantity": supply_q,
        "solver_name": solver_name,
        "solver_status": status_str,
        "is_feasible": True,
        "optimization_mode": mode_label,
        "distribution_rule": distribution_rule,
        "optional_constraints": {
            "planning_limits": planning_limits or {},
            "max_country_units": max_country_units,
            "min_opportunity_units": min_opportunity_units,
        },
        "total_allocated": total_alloc_final,
        "unallocated_surplus": validation["unallocated_surplus"],
        "pct_allocated": pct_alloc,
        "pct_unallocated": pct_unalloc,
        "allocations_df": alloc_df,
        "constraint_validation": validation,
        "summary_message": (
            f"Solved ({solver_name}: {status_str}). Allocated {total_alloc_final:g} / {supply_q:g} {unit} "
            f"({fmt_pct_or_na(pct_alloc)} of entered pool); unallocated = {validation['unallocated_surplus']:g} {unit} "
            f"({fmt_pct_or_na(pct_unalloc)})."
        ),
    }


def build_resource_allocation_choropleth(
    map_df: pd.DataFrame,
    geojson: Dict[str, Any],
) -> go.Figure:
    """Build View 2: Interactive Africa Resource Allocation Map showing quantities and percentage shares."""
    df = map_df.copy()
    funded_df = df[df["allocated_quantity_plot"].notna() & (df["allocated_quantity_plot"] > 0)].copy()
    non_funded_df = df[~(df["allocated_quantity_plot"].notna() & (df["allocated_quantity_plot"] > 0))].copy()

    res_type = str(df["resource_type"].iloc[0]) if not df.empty else "Resource"
    unit = str(df["unit"].iloc[0]) if not df.empty else "units"
    cat = str(df["intervention_category"].iloc[0]) if not df.empty else ""
    src_status = str(df["source_contribution_status"].iloc[0]) if not df.empty else ""

    def _hover(sub_df: pd.DataFrame) -> List[str]:
        texts = []
        for _, r in sub_df.iterrows():
            evi_txt = f"{r['evi_primary_score']:.2f}/100" if pd.notna(r["evi_primary_score"]) else "Insufficient Data"
            qty_txt = (
                f"{r['allocated_quantity_plot']:g} {r['unit']}"
                if pd.notna(r["allocated_quantity_plot"])
                else "No allocation assigned (N/A)"
            )
            share_txt = fmt_pct_or_na(r.get("allocation_share_pct"))
            texts.append(
                f"<b>{r['country']} ({r['iso3']})</b><br>"
                f"Subregion: {r['subregion']}<br>"
                f"<b>Allocation Status:</b> {r['allocation_coverage_status']}<br>"
                f"<b>Allocated Quantity:</b> {qty_txt}<br>"
                f"<b>Allocation Share (% of Entered {r['unit']} Pool):</b> {share_txt}<br>"
                f"<b>Resource Type:</b> {r['resource_type']}<br>"
                f"<b>Category:</b> {r['intervention_category']}<br>"
                f"<b>Provenance:</b> {r['source_contribution_status']} ({r['allocation_status']})<br>"
                f"<b>EVI Context:</b> {evi_txt} ({r['evi_coverage_status']})<br>"
                f"<i>Click polygon to inspect country allocation details</i>"
            )
        return texts

    fig = go.Figure()

    if not non_funded_df.empty:
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=non_funded_df["iso3"],
                featureidkey="properties.iso_a3",
                z=[0] * len(non_funded_df),
                colorscale=[[0.0, "#DCDCDC"], [1.0, "#DCDCDC"]],
                showscale=False,
                marker_line_color="#777777",
                marker_line_width=0.7,
                text=_hover(non_funded_df),
                hoverinfo="text",
                name="No Allocation Assigned (N/A — Never Treated as 0)",
                showlegend=True,
            )
        )

    if not funded_df.empty:
        z_max = float(funded_df["allocated_quantity_plot"].max())
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=funded_df["iso3"],
                featureidkey="properties.iso_a3",
                z=funded_df["allocated_quantity_plot"],
                zmin=0,
                zmax=max(z_max, 1.0),
                colorscale=[
                    [0.0, "#A5D6A7"],
                    [0.5, "#2E7D32"],
                    [1.0, "#0D3B1E"],
                ],
                colorbar=dict(
                    title=f"Allocated<br>({unit})",
                    thickness=15,
                    len=0.65,
                    x=0.98,
                ),
                marker_line_color="#222222",
                marker_line_width=0.9,
                text=_hover(funded_df),
                hoverinfo="text",
                name=f"Funded ({unit})",
                showlegend=False,
            )
        )

    fig.update_geos(
        visible=False,
        lonaxis_range=LON_RANGE,
        lataxis_range=LAT_RANGE,
        projection_type="mercator",
    )
    fig.update_layout(
        title=dict(
            text=(
                f"Africa Resource Allocation Map — {res_type} ({unit}) [{src_status}]<br>"
                f"<sup>Category: {cat} | Hover/Click for Quantity & Share % | Grey = No Allocation (N/A)</sup>"
            ),
            x=0.01,
            font=dict(size=14),
        ),
        margin=dict(l=0, r=0, t=58, b=10),
        height=520,
        clickmode="event+select",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.04,
            xanchor="left",
            x=0.01,
            font=dict(size=11),
        ),
    )
    return fig


def build_allocation_coverage_choropleth(
    map_df: pd.DataFrame,
    geojson: Dict[str, Any],
) -> go.Figure:
    """Build View 3: Interactive Allocation Priority and Coverage Map across all 54 GeoJSON features."""
    df = map_df.copy()
    fig = go.Figure()

    for status_label in MAP_COVERAGE_STATUSES:
        sub = df[df["allocation_coverage_status"] == status_label]
        if sub.empty:
            continue
        color = COVERAGE_STATUS_COLORS.get(status_label, "#CCCCCC")
        hover_texts = []
        for _, r in sub.iterrows():
            evi_txt = f"{r['evi_primary_score']:.2f}/100" if pd.notna(r["evi_primary_score"]) else "Insufficient Data"
            share_txt = fmt_pct_or_na(r.get("allocation_share_pct"))
            hover_texts.append(
                f"<b>{r['country']} ({r['iso3']})</b><br>"
                f"Subregion: {r['subregion']}<br>"
                f"<b>Coverage Status:</b> {status_label}<br>"
                f"<b>Allocation:</b> {r['allocation_display']}<br>"
                f"<b>Allocation Share (%):</b> {share_txt}<br>"
                f"<b>Category:</b> {r['intervention_category']}<br>"
                f"<b>EVI Context:</b> {evi_txt} ({r['evi_coverage_status']})<br>"
                f"<i>Click polygon to inspect country details</i>"
            )
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=sub["iso3"],
                featureidkey="properties.iso_a3",
                z=[1] * len(sub),
                colorscale=[[0.0, color], [1.0, color]],
                showscale=False,
                marker_line_color="#333333",
                marker_line_width=0.75,
                text=hover_texts,
                hoverinfo="text",
                name=f"{status_label} ({len(sub)})",
                showlegend=True,
            )
        )

    fig.update_geos(
        visible=False,
        lonaxis_range=LON_RANGE,
        lataxis_range=LAT_RANGE,
        projection_type="mercator",
    )
    fig.update_layout(
        title=dict(
            text=(
                "Africa Allocation Priority & Coverage Status Map (All 54 GeoJSON Features)<br>"
                "<sup>Distinguishes Funded, Unfunded, Eligible, Insufficient Evidence, Filtered-Out & Ineligible</sup>"
            ),
            x=0.01,
            font=dict(size=14),
        ),
        margin=dict(l=0, r=0, t=58, b=10),
        height=520,
        clickmode="event+select",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.06,
            xanchor="left",
            x=0.01,
            font=dict(size=10),
        ),
    )
    return fig


def save_scenario_run(
    project_root: Path,
    optimization_result: Dict[str, Any],
    selection_result: Dict[str, Any],
) -> Dict[str, str]:
    runs_dir = get_allocations_dir(project_root) / "scenario_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    scen_id = optimization_result["scenario_id"]
    json_path = runs_dir / f"{scen_id}.json"
    csv_path = runs_dir / f"{scen_id}_allocations.csv"

    alloc_df: pd.DataFrame = optimization_result["allocations_df"]
    alloc_df.to_csv(csv_path, index=False)

    payload = {
        k: v
        for k, v in optimization_result.items()
        if k != "allocations_df"
    }
    payload["selection_summary"] = {
        "top_n_requested": selection_result.get("top_n_requested"),
        "eligible_count": selection_result.get("eligible_count"),
        "selected_count": selection_result.get("selected_count"),
        "selection_note": selection_result.get("selection_note"),
    }
    payload["allocations"] = alloc_df.to_dict(orient="records")

    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return {
        "scenario_json_path": str(json_path),
        "proposed_csv_path": str(csv_path),
    }


def load_saved_scenarios(project_root: Path) -> List[Dict[str, Any]]:
    runs_dir = get_allocations_dir(project_root) / "scenario_runs"
    if not runs_dir.exists():
        return []
    scenarios: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.glob("SCEN-*.json"), reverse=True):
        scenarios.append(json.loads(p.read_text(encoding="utf-8")))
    return scenarios


def confirm_allocation_deployment(
    project_root: Path,
    allocation_record: Dict[str, Any],
    deployment_evidence: str,
    confirmed_by: str,
    deployment_date: str,
) -> Dict[str, Any]:
    """
    Promote a `proposed` allocation record to `confirmed_deployed` ONLY when:
      1. Backed by a `verified_actual` contribution.
      2. `allocated_quantity` is strictly greater than 0.
      3. The allocation is not already `confirmed_deployed` and has not already been confirmed
         in `confirmed_deployments.csv` (prevents duplicate confirmations).
      4. Explicit deployment confirmation evidence, confirmer, and date are supplied.
    """
    if allocation_record.get("allocation_status") == ALLOCATION_STATUS_CONFIRMED:
        raise ValueError(
            f"Allocation '{allocation_record.get('allocation_id')}' is already 'confirmed_deployed' "
            "and cannot be confirmed again."
        )
    if allocation_record.get("source_contribution_status") != CONTRIBUTION_STATUS_VERIFIED:
        raise ValueError(
            "Only allocations funded by a 'verified_actual' contribution can be confirmed as "
            "'confirmed_deployed'. Hypothetical planning scenarios cannot enter actual deployment logs."
        )

    raw_qty = allocation_record.get("allocated_quantity")
    if raw_qty is None or pd.isna(raw_qty) or float(raw_qty) <= 0.0:
        raise ValueError(
            "Allocations with zero or negative allocated_quantity cannot be confirmed as deployed."
        )

    if not deployment_evidence or not str(deployment_evidence).strip():
        raise ValueError("deployment_evidence is required before confirming deployment.")
    if not confirmed_by or not str(confirmed_by).strip():
        raise ValueError("confirmed_by is required before confirming deployment.")
    if not deployment_date or not str(deployment_date).strip():
        raise ValueError("deployment_date is required before confirming deployment.")

    source_alloc_id = str(allocation_record["allocation_id"])
    deploy_csv = get_allocations_dir(project_root) / "confirmed_deployments.csv"
    existing_df: Optional[pd.DataFrame] = None
    if deploy_csv.exists():
        existing_df = pd.read_csv(deploy_csv)
        already_confirmed_ids = set(existing_df["allocation_id"].astype(str).tolist())
        if "supersedes_allocation_id" in existing_df.columns:
            already_confirmed_ids.update(
                existing_df["supersedes_allocation_id"].dropna().astype(str).tolist()
            )
        if source_alloc_id in already_confirmed_ids:
            raise ValueError(
                f"Duplicate deployment confirmation rejected: allocation '{source_alloc_id}' "
                "has already been confirmed in confirmed_deployments.csv."
            )

    confirmed_rec = dict(allocation_record)
    confirmed_rec["supersedes_allocation_id"] = source_alloc_id
    confirmed_rec["allocation_id"] = f"DEPLOY-{uuid.uuid4().hex[:10].upper()}"
    confirmed_rec["is_latest_version"] = True
    confirmed_rec["allocation_status"] = ALLOCATION_STATUS_CONFIRMED
    confirmed_rec["deployment_evidence"] = str(deployment_evidence).strip()
    confirmed_rec["confirmed_by"] = str(confirmed_by).strip()
    confirmed_rec["confirmed_at_utc"] = _utc_now_iso()
    confirmed_rec["deployment_date"] = str(deployment_date).strip()

    new_df = pd.DataFrame([confirmed_rec])
    if existing_df is not None:
        if "supersedes_allocation_id" in existing_df.columns:
            existing_df.loc[
                existing_df["allocation_id"] == confirmed_rec["supersedes_allocation_id"],
                "is_latest_version",
            ] = False
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(deploy_csv, index=False)
    return confirmed_rec