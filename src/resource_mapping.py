"""
EduRescue - Phase 9: Resource Contribution Registry, Category-Separated Ranking & Map Frame Builder
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.country_analysis import load_country_analysis_data
from src.interventions import generate_country_recommendations


CATEGORY_LEARNING = "Foundational literacy and numeracy support / Learning recovery programmes"
CATEGORY_GENDER = "Gender-responsive education access and retention"

VALID_INTERVENTION_CATEGORIES = (CATEGORY_LEARNING, CATEGORY_GENDER)

RESOURCE_CATALOGUE: Dict[str, Dict[str, Any]] = {
    "Foundational Literacy & Numeracy Learning Kits": {
        "compatible_category": CATEGORY_LEARNING,
        "unit": "kits",
        "divisible": False,
        "description": "Printed learner workbooks, reading cards, and numeracy manipulatives.",
    },
    "Structured Pedagogy & Curriculum Guides": {
        "compatible_category": CATEGORY_LEARNING,
        "unit": "guides",
        "divisible": False,
        "description": "Structured lesson guides and formative assessment checklists.",
    },
    "Foundational Learning Programme Grant": {
        "compatible_category": CATEGORY_LEARNING,
        "unit": "USD",
        "divisible": True,
        "description": "Monetary programme funding earmarked for foundational learning recovery.",
    },
    "Targeted Student Retention Stipend Vouchers": {
        "compatible_category": CATEGORY_GENDER,
        "unit": "vouchers",
        "divisible": False,
        "description": "Targeted educational support vouchers for level-specific gender parity gaps.",
    },
    "Gender-Responsive Access & Retention Grant": {
        "compatible_category": CATEGORY_GENDER,
        "unit": "USD",
        "divisible": True,
        "description": "Monetary programme funding earmarked for gender-responsive access/retention.",
    },
}

CONTRIBUTION_STATUS_HYPOTHETICAL = "hypothetical_planning"
CONTRIBUTION_STATUS_PENDING = "verification_pending"
CONTRIBUTION_STATUS_VERIFIED = "verified_actual"

VALID_CONTRIBUTION_STATUSES = {
    CONTRIBUTION_STATUS_HYPOTHETICAL,
    CONTRIBUTION_STATUS_PENDING,
    CONTRIBUTION_STATUS_VERIFIED,
}

MAP_COVERAGE_STATUSES = [
    "Selected & Funded",
    "Selected but Unfunded",
    "Eligible (Not Selected)",
    "Excluded (Insufficient Evidence)",
    "Excluded by Active Filters",
    "No Eligible Recommendation",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_pct_or_na(val: Any) -> str:
    """Format a percentage safely, returning 'N/A' when missing or zero-denominator."""
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.2f}%"


def get_allocations_dir(project_root: Path) -> Path:
    alloc_dir = project_root / "data" / "allocations"
    alloc_dir.mkdir(parents=True, exist_ok=True)
    return alloc_dir


def create_contribution_record(
    contributor_name: str,
    resource_type: str,
    quantity: float,
    availability_date: str,
    provenance_source: str,
    record_status: str = CONTRIBUTION_STATUS_HYPOTHETICAL,
    verification_evidence: str = "",
    geographic_scope: str = "all_eligible",
    allowed_values: Optional[Sequence[str]] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """Create and validate a contribution record (`hypothetical_planning` or `verification_pending`)."""
    if resource_type not in RESOURCE_CATALOGUE:
        raise ValueError(
            f"Unsupported resource_type '{resource_type}'. Must be one of: {list(RESOURCE_CATALOGUE.keys())}"
        )
    if not contributor_name or not str(contributor_name).strip():
        raise ValueError("contributor_name must be a non-empty string.")
    if not provenance_source or not str(provenance_source).strip():
        raise ValueError("provenance_source must be a non-empty string.")
    if not availability_date or not str(availability_date).strip():
        raise ValueError("availability_date must be provided (ISO date string).")

    qty_f = float(quantity)
    if np.isnan(qty_f) or qty_f <= 0.0:
        raise ValueError("Resource quantity must be strictly greater than 0.")

    spec = RESOURCE_CATALOGUE[resource_type]
    if not spec["divisible"] and not float(qty_f).is_integer():
        raise ValueError(
            f"Resource '{resource_type}' (unit: {spec['unit']}) is discrete and requires an integer quantity."
        )

    if record_status == CONTRIBUTION_STATUS_VERIFIED:
        raise ValueError(
            "Contributions cannot be created directly as 'verified_actual'. Submit as "
            "'verification_pending' with evidence and complete authorised verification via "
            "authorize_contribution_verification()."
        )
    if record_status not in {CONTRIBUTION_STATUS_HYPOTHETICAL, CONTRIBUTION_STATUS_PENDING}:
        raise ValueError(
            f"Invalid initial record_status '{record_status}'. Expected "
            f"'{CONTRIBUTION_STATUS_HYPOTHETICAL}' or '{CONTRIBUTION_STATUS_PENDING}'."
        )

    ev_clean = str(verification_evidence or "").strip()
    if record_status == CONTRIBUTION_STATUS_PENDING and not ev_clean:
        raise ValueError(
            "verification_evidence is required when submitting a contribution as 'verification_pending'."
        )

    if geographic_scope not in {"all_eligible", "subregion", "iso3_list"}:
        raise ValueError("geographic_scope must be 'all_eligible', 'subregion', or 'iso3_list'.")

    clean_allowed = [str(v).strip() for v in (allowed_values or []) if str(v).strip()]
    if geographic_scope in {"subregion", "iso3_list"} and not clean_allowed:
        raise ValueError(f"allowed_values must be non-empty when geographic_scope='{geographic_scope}'.")

    rec_id = f"CONTRIB-{uuid.uuid4().hex[:10].upper()}"
    return {
        "contribution_id": rec_id,
        "supersedes_id": None,
        "is_latest_version": True,
        "event_type": "created",
        "created_at_utc": _utc_now_iso(),
        "record_status": record_status,
        "contributor_name": str(contributor_name).strip(),
        "resource_type": resource_type,
        "compatible_category": spec["compatible_category"],
        "quantity": int(qty_f) if not spec["divisible"] else round(qty_f, 2),
        "unit": spec["unit"],
        "divisible": bool(spec["divisible"]),
        "geographic_scope": geographic_scope,
        "allowed_values": clean_allowed,
        "availability_date": str(availability_date).strip(),
        "provenance_source": str(provenance_source).strip(),
        "verification_evidence": ev_clean,
        "authorized_by": None,
        "authorized_at_utc": None,
        "verification_notes": "",
        "notes": str(notes or "").strip(),
    }


def append_contribution_to_registry(project_root: Path, record: Dict[str, Any]) -> Path:
    reg_path = get_allocations_dir(project_root) / "contribution_registry.json"
    existing: List[Dict[str, Any]] = []
    if reg_path.exists():
        existing = json.loads(reg_path.read_text(encoding="utf-8"))

    sup_id = record.get("supersedes_id")
    if sup_id:
        for item in existing:
            if item.get("contribution_id") == sup_id:
                item["is_latest_version"] = False

    existing.append(record)
    reg_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return reg_path


def load_contribution_registry(
    project_root: Path,
    latest_only: bool = True,
) -> List[Dict[str, Any]]:
    reg_path = get_allocations_dir(project_root) / "contribution_registry.json"
    if not reg_path.exists():
        return []
    records: List[Dict[str, Any]] = json.loads(reg_path.read_text(encoding="utf-8"))
    if latest_only:
        return [r for r in records if r.get("is_latest_version", True)]
    return records


def authorize_contribution_verification(
    project_root: Path,
    contribution_id: str,
    authorized_by: str,
    verification_notes: str,
    verification_evidence: Optional[str] = None,
) -> Dict[str, Any]:
    """Promote `verification_pending` to `verified_actual` via an append-only superseding record."""
    if not authorized_by or not str(authorized_by).strip():
        raise ValueError("authorized_by is required to authorise a contribution as 'verified_actual'.")
    if not verification_notes or not str(verification_notes).strip():
        raise ValueError("verification_notes are required for audit traceability.")

    all_records = load_contribution_registry(project_root, latest_only=False)
    target = next(
        (r for r in all_records if r["contribution_id"] == contribution_id and r.get("is_latest_version", True)),
        None,
    )
    if target is None:
        raise ValueError(f"Active contribution '{contribution_id}' not found in registry.")
    if target["record_status"] == CONTRIBUTION_STATUS_HYPOTHETICAL:
        raise ValueError("A 'hypothetical_planning' record cannot be promoted directly to 'verified_actual'.")
    if target["record_status"] == CONTRIBUTION_STATUS_VERIFIED:
        raise ValueError(f"Contribution '{contribution_id}' is already 'verified_actual'.")

    final_evidence = (
        str(verification_evidence).strip()
        if verification_evidence is not None and str(verification_evidence).strip()
        else str(target.get("verification_evidence", "")).strip()
    )
    if not final_evidence:
        raise ValueError("Cannot promote to 'verified_actual' without documented verification_evidence.")

    superseding = dict(target)
    superseding["contribution_id"] = f"CONTRIB-{uuid.uuid4().hex[:10].upper()}"
    superseding["supersedes_id"] = target["contribution_id"]
    superseding["is_latest_version"] = True
    superseding["event_type"] = "authorized_verification"
    superseding["created_at_utc"] = _utc_now_iso()
    superseding["record_status"] = CONTRIBUTION_STATUS_VERIFIED
    superseding["verification_evidence"] = final_evidence
    superseding["authorized_by"] = str(authorized_by).strip()
    superseding["authorized_at_utc"] = _utc_now_iso()
    superseding["verification_notes"] = str(verification_notes).strip()

    append_contribution_to_registry(project_root, superseding)
    return superseding


def collect_and_rank_opportunities_by_category(
    data: Dict[str, pd.DataFrame],
    filtered_out_isos: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build category-separated ranked opportunity tables from Phase 8 outputs."""
    evi_df = data["evi"]
    excluded_set = {str(x).strip().upper() for x in (filtered_out_isos or [])}

    raw_opps_by_cat: Dict[str, List[Dict[str, Any]]] = {
        CATEGORY_LEARNING: [],
        CATEGORY_GENDER: [],
    }
    excluded_audit: List[Dict[str, Any]] = []
    country_status_map: Dict[str, str] = {}

    for _, row in evi_df.iterrows():
        iso3 = str(row["iso3"])
        country = str(row["country"])
        subregion = str(row["subregion"])
        is_filtered = iso3 in excluded_set

        rec_bundle = generate_country_recommendations(
            iso3=iso3,
            data=data,
            is_filtered_out=is_filtered,
        )

        status = rec_bundle["status"]
        country_status_map[iso3] = status

        if status != "recommendations_generated" or not rec_bundle["recommendations"]:
            excluded_audit.append(
                {
                    "iso3": iso3,
                    "country": country,
                    "subregion": subregion,
                    "phase8_status": status,
                    "evi_primary_score": float(row["evi_primary_score"])
                    if pd.notna(row["evi_primary_score"])
                    else np.nan,
                    "evi_coverage_status": str(row["evi_coverage_status"]),
                    "exclusion_reason": rec_bundle["status_message"],
                }
            )
            continue

        for rec in rec_bundle["recommendations"]:
            cat = str(rec["intervention_category"])
            sig_score = rec.get("evidence_signal_score")
            if sig_score is None or pd.isna(sig_score):
                excluded_audit.append(
                    {
                        "iso3": iso3,
                        "country": country,
                        "subregion": subregion,
                        "phase8_status": status,
                        "evi_primary_score": float(row["evi_primary_score"])
                        if pd.notna(row["evi_primary_score"])
                        else np.nan,
                        "evi_coverage_status": str(row["evi_coverage_status"]),
                        "exclusion_reason": f"Recommendation '{rec['intervention_name']}' lacks a scored signal.",
                    }
                )
                continue

            if cat not in raw_opps_by_cat:
                raw_opps_by_cat[cat] = []

            cat_slug = "LEARN" if cat == CATEGORY_LEARNING else "GENDER"
            raw_opps_by_cat[cat].append(
                {
                    "opportunity_id": f"{iso3}__{cat_slug}__{len(raw_opps_by_cat[cat]) + 1}",
                    "iso3": iso3,
                    "country": country,
                    "subregion": subregion,
                    "intervention_name": str(rec["intervention_name"]),
                    "intervention_category": cat,
                    "evidence_signal_score": round(float(sig_score), 4),
                    "primary_dimensions_available": int(row["primary_dimensions_available"]),
                    "evi_coverage_status": str(row["evi_coverage_status"]),
                    "evi_primary_score_context": round(float(row["evi_primary_score"]), 2)
                    if pd.notna(row["evi_primary_score"])
                    else np.nan,
                    "evi_category_context": str(row["evi_category"]),
                    "supporting_indicators": ", ".join(rec["supporting_indicators"]),
                    "observed_values": str(rec["observed_values"]),
                    "observation_years": ", ".join(str(y) for y in rec["observation_years"]),
                    "evidence_classification": str(rec["evidence_classification"]),
                    "evidence_strength_label": str(rec["evidence_strength_label"]),
                    "rationale": str(rec["rationale"]),
                    "disclaimer": str(rec["disclaimer"]),
                }
            )

    ranked_tables: Dict[str, pd.DataFrame] = {}
    for cat, items in raw_opps_by_cat.items():
        if not items:
            ranked_tables[cat] = pd.DataFrame()
            continue

        df_cat = pd.DataFrame(items).sort_values(
            by=["evidence_signal_score", "iso3", "intervention_name"],
            ascending=[False, True, True],
        ).reset_index(drop=True)

        ranks: List[int] = []
        for idx, r in df_cat.iterrows():
            if idx == 0:
                ranks.append(1)
            else:
                prev = df_cat.iloc[idx - 1]
                same_signal = np.isclose(
                    r["evidence_signal_score"], prev["evidence_signal_score"], atol=1e-6
                )
                ranks.append(ranks[-1] if same_signal else idx + 1)

        df_cat["category_rank"] = ranks
        rank_counts = df_cat["category_rank"].value_counts().to_dict()
        df_cat["is_tied_rank"] = df_cat["category_rank"].map(lambda rk: rank_counts.get(rk, 0) > 1)
        df_cat["ranking_explanation"] = df_cat.apply(
            lambda r: (
                f"Rank #{int(r['category_rank'])} within '{cat}' "
                f"(Signal={r['evidence_signal_score']:.2f}"
                + ("; TIED on evidence signal" if r["is_tied_rank"] else "")
                + f"; EVI context={r['evi_primary_score_context']}, Coverage={int(r['primary_dimensions_available'])}/2)"
            ),
            axis=1,
        )
        ranked_tables[cat] = df_cat

    return {
        "ranked_by_category": ranked_tables,
        "excluded_countries_df": pd.DataFrame(excluded_audit),
        "country_status_map": country_status_map,
    }


def match_and_select_top_n_opportunities(
    contribution: Dict[str, Any],
    ranked_by_category: Dict[str, pd.DataFrame],
    top_n: int = 5,
) -> Dict[str, Any]:
    """Match a contribution to its compatible category and select up to Top-N opportunities."""
    if top_n < 1:
        raise ValueError("top_n must be >= 1.")

    target_cat = contribution["compatible_category"]
    cat_df = ranked_by_category.get(target_cat, pd.DataFrame())

    if cat_df.empty:
        return {
            "contribution_id": contribution["contribution_id"],
            "compatible_category": target_cat,
            "top_n_requested": int(top_n),
            "eligible_count": 0,
            "selected_count": 0,
            "selected_df": pd.DataFrame(),
            "non_selected_df": pd.DataFrame(),
            "selection_note": f"No eligible Phase 8 opportunities exist in category '{target_cat}'.",
        }

    scope = contribution.get("geographic_scope", "all_eligible")
    allowed = set(contribution.get("allowed_values", []))

    eligible_rows: List[pd.Series] = []
    excluded_rows: List[Dict[str, Any]] = []

    for _, row in cat_df.iterrows():
        if scope == "subregion" and row["subregion"] not in allowed:
            excluded_rows.append(
                {
                    "iso3": row["iso3"],
                    "country": row["country"],
                    "intervention_name": row["intervention_name"],
                    "category_rank": int(row["category_rank"]),
                    "reason": f"Excluded by resource subregion restriction (allowed: {sorted(allowed)})",
                }
            )
            continue
        if scope == "iso3_list" and row["iso3"] not in allowed:
            excluded_rows.append(
                {
                    "iso3": row["iso3"],
                    "country": row["country"],
                    "intervention_name": row["intervention_name"],
                    "category_rank": int(row["category_rank"]),
                    "reason": f"Excluded by resource ISO3 country restriction (allowed: {sorted(allowed)})",
                }
            )
            continue
        eligible_rows.append(row)

    if not eligible_rows:
        return {
            "contribution_id": contribution["contribution_id"],
            "compatible_category": target_cat,
            "top_n_requested": int(top_n),
            "eligible_count": 0,
            "selected_count": 0,
            "selected_df": pd.DataFrame(),
            "non_selected_df": pd.DataFrame(excluded_rows),
            "selection_note": (
                f"0 eligible opportunities in '{target_cat}' matched the contribution's geographic scope."
            ),
        }

    elig_df = pd.DataFrame(eligible_rows).reset_index(drop=True)
    elig_df["eligible_pool_rank"] = range(1, len(elig_df) + 1)

    selected_df = elig_df.head(top_n).copy()
    cut_df = elig_df.iloc[top_n:].copy()

    for _, row in cut_df.iterrows():
        excluded_rows.append(
            {
                "iso3": row["iso3"],
                "country": row["country"],
                "intervention_name": row["intervention_name"],
                "category_rank": int(row["category_rank"]),
                "reason": (
                    f"Outside Top-{top_n} cutoff within '{target_cat}' "
                    f"(eligible pool position #{int(row['eligible_pool_rank'])})"
                ),
            }
        )

    actual_selected = int(len(selected_df))
    if actual_selected < top_n:
        note = (
            f"Requested Top {top_n} in '{target_cat}', but only {actual_selected} eligible "
            "opportunity(ies) matched; selected all available without fabricating additional entries."
        )
    else:
        note = f"Selected Top {actual_selected} of {len(elig_df)} eligible opportunities in '{target_cat}'."

    return {
        "contribution_id": contribution["contribution_id"],
        "compatible_category": target_cat,
        "top_n_requested": int(top_n),
        "eligible_count": int(len(elig_df)),
        "selected_count": actual_selected,
        "selected_df": selected_df,
        "non_selected_df": pd.DataFrame(excluded_rows),
        "selection_note": note,
    }


def build_country_allocation_map_frame(
    evi_df: pd.DataFrame,
    opp_bundle: Dict[str, Any],
    selection_result: Dict[str, Any],
    optimization_result: Dict[str, Any],
    filtered_out_isos: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Build a 54-row country-level DataFrame aligned 1:1 with `evi_scores.csv` / `custom_geo.json`.
    Calculates:
      allocation_share_pct = allocated_quantity / original_user_entered_resource_quantity * 100
    NOTE: `allocation_status` is ALWAYS `'proposed'` for solver outputs (never `'confirmed_deployed'`
    merely because `source_contribution_status == 'verified_actual'`).
    """
    filtered_set = {str(x).strip().upper() for x in (filtered_out_isos or [])}
    country_status_map = opp_bundle.get("country_status_map", {})
    target_cat = selection_result.get("compatible_category", "")
    cat_df = opp_bundle.get("ranked_by_category", {}).get(target_cat, pd.DataFrame())
    eligible_isos_in_cat = set(cat_df["iso3"].tolist()) if not cat_df.empty else set()

    sel_df = selection_result.get("selected_df", pd.DataFrame())
    selected_isos = set(sel_df["iso3"].tolist()) if not sel_df.empty else set()

    alloc_df = optimization_result.get("allocations_df", pd.DataFrame())
    funded_by_iso: Dict[str, float] = {}
    if not alloc_df.empty:
        for iso, grp in alloc_df.groupby("iso3"):
            funded_by_iso[str(iso)] = float(grp["allocated_quantity"].sum())

    unit = str(optimization_result.get("unit", ""))
    res_type = str(optimization_result.get("resource_type", ""))
    src_status = str(optimization_result.get("source_contribution_status", ""))
    original_supply_q = float(optimization_result.get("supply_quantity", 0.0))
    total_allocated_q = float(optimization_result.get("total_allocated", 0.0))
    unallocated_q = float(optimization_result.get("unallocated_surplus", 0.0))
    alloc_status = "proposed"

    rows: List[Dict[str, Any]] = []
    for _, erow in evi_df.iterrows():
        iso3 = str(erow["iso3"])
        country = str(erow["country"])
        subregion = str(erow["subregion"])
        p8_status = country_status_map.get(iso3, "assessment_only")
        n_dims = int(erow["primary_dimensions_available"])

        if iso3 in filtered_set or p8_status == "filtered_out":
            cov_status = "Excluded by Active Filters"
            alloc_plot_val = np.nan
            alloc_share_pct = np.nan
            alloc_display = "Excluded by Active Filters (N/A)"
        elif n_dims == 0 or pd.isna(erow["evi_primary_score"]) or p8_status == "insufficient_evidence":
            cov_status = "Excluded (Insufficient Evidence)"
            alloc_plot_val = np.nan
            alloc_share_pct = np.nan
            alloc_display = "Insufficient EVI Evidence (N/A)"
        elif iso3 in selected_isos:
            qty = funded_by_iso.get(iso3, 0.0)
            if qty > 0.0:
                cov_status = "Selected & Funded"
                alloc_plot_val = qty
                alloc_share_pct = (
                    round((qty / original_supply_q) * 100.0, 2)
                    if original_supply_q > 0.0
                    else np.nan
                )
                alloc_display = f"{qty:g} {unit} ({fmt_pct_or_na(alloc_share_pct)} of entered pool, {alloc_status})"
            else:
                cov_status = "Selected but Unfunded"
                alloc_plot_val = np.nan
                alloc_share_pct = np.nan
                alloc_display = f"0 {unit} (Selected in Top-N, Unfunded; Share: N/A)"
        elif iso3 in eligible_isos_in_cat:
            cov_status = "Eligible (Not Selected)"
            alloc_plot_val = np.nan
            alloc_share_pct = np.nan
            alloc_display = "Eligible in Category (Outside Top-N / Scope; N/A)"
        else:
            cov_status = "No Eligible Recommendation"
            alloc_plot_val = np.nan
            alloc_share_pct = np.nan
            alloc_display = f"No Eligible Recommendation in '{target_cat}' (N/A)"

        rows.append(
            {
                "iso3": iso3,
                "country": country,
                "subregion": subregion,
                "evi_primary_score": float(erow["evi_primary_score"])
                if pd.notna(erow["evi_primary_score"])
                else np.nan,
                "evi_category": str(erow["evi_category"]),
                "evi_coverage_status": str(erow["evi_coverage_status"]),
                "allocation_coverage_status": cov_status,
                "allocated_quantity_plot": alloc_plot_val,
                "allocation_share_pct": alloc_share_pct,
                "allocation_display": alloc_display,
                "resource_type": res_type,
                "intervention_category": target_cat,
                "unit": unit,
                "original_supply_quantity": original_supply_q,
                "total_allocated_quantity": total_allocated_q,
                "unallocated_surplus_quantity": unallocated_q,
                "source_contribution_status": src_status,
                "allocation_status": alloc_status,
            }
        )

    return pd.DataFrame(rows)


def get_country_allocation_details(
    iso3: str,
    evi_df: pd.DataFrame,
    opp_bundle: Dict[str, Any],
    selection_result: Dict[str, Any],
    optimization_result: Dict[str, Any],
    additional_optimization_results: Optional[Sequence[Dict[str, Any]]] = None,
    filtered_out_isos: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Assemble country allocation detail payload including `allocation_share_pct`."""
    iso_clean = str(iso3).strip().upper()
    match = evi_df[evi_df["iso3"] == iso_clean]
    if match.empty:
        raise ValueError(f"ISO3 '{iso_clean}' not found in evi_scores.csv")
    erow = match.iloc[0]

    map_df = build_country_allocation_map_frame(
        evi_df=evi_df,
        opp_bundle=opp_bundle,
        selection_result=selection_result,
        optimization_result=optimization_result,
        filtered_out_isos=filtered_out_isos,
    )
    m_row = map_df[map_df["iso3"] == iso_clean].iloc[0]

    all_opt_results = [optimization_result] + list(additional_optimization_results or [])
    country_records: List[Dict[str, Any]] = []

    for opt_res in all_opt_results:
        adf = opt_res.get("allocations_df", pd.DataFrame())
        if adf.empty:
            continue
        sub = adf[adf["iso3"] == iso_clean]
        pool_supply_q = float(opt_res.get("supply_quantity", 0.0))
        for _, arow in sub.iterrows():
            qty = float(arow["allocated_quantity"])
            rec_share = (
                round((qty / pool_supply_q) * 100.0, 2)
                if (qty > 0.0 and pool_supply_q > 0.0)
                else (0.0 if qty == 0.0 and pool_supply_q > 0.0 else np.nan)
            )
            country_records.append(
                {
                    "country": str(erow["country"]),
                    "iso3": iso_clean,
                    "subregion": str(erow["subregion"]),
                    "intervention_name": str(arow["intervention_name"]),
                    "intervention_category": str(arow["intervention_category"]),
                    "supporting_indicators": str(arow["supporting_indicators"]),
                    "observed_values": str(arow.get("observed_values", "See Phase 8 evidence")),
                    "observation_years": str(arow["observation_years"]),
                    "evidence_signal_score": float(arow["evidence_signal_score"]),
                    "evidence_strength_label": str(
                        arow.get("evidence_strength_label", "Candidate Intervention Requiring Local Validation")
                    ),
                    "evi_score_context": float(erow["evi_primary_score"])
                    if pd.notna(erow["evi_primary_score"])
                    else np.nan,
                    "evi_coverage_context": str(erow["evi_coverage_status"]),
                    "resource_type": str(arow["resource_type"]),
                    "allocated_quantity": arow["allocated_quantity"],
                    "allocation_share_pct": rec_share,
                    "unit": str(arow["unit"]),
                    "selected_rank": int(arow["category_rank"]),
                    "allocation_status": str(arow["allocation_status"]),
                    "source_contribution_status": str(arow["source_contribution_status"]),
                    "selected_but_unfunded": bool(qty <= 0.0),
                    "limitations_and_disclaimer": (
                        f"{arow['disclaimer']} | {erow['analytical_warnings']}"
                    ),
                }
            )

    for cat_name, cdf in opp_bundle.get("ranked_by_category", {}).items():
        if cdf.empty:
            continue
        c_sub = cdf[cdf["iso3"] == iso_clean]
        for _, orow in c_sub.iterrows():
            already_listed = any(
                r["intervention_name"] == orow["intervention_name"]
                and r["intervention_category"] == cat_name
                for r in country_records
            )
            if not already_listed:
                is_sel_unfunded = (
                    m_row["allocation_coverage_status"] == "Selected but Unfunded"
                    and cat_name == selection_result.get("compatible_category")
                )
                country_records.append(
                    {
                        "country": str(erow["country"]),
                        "iso3": iso_clean,
                        "subregion": str(erow["subregion"]),
                        "intervention_name": str(orow["intervention_name"]),
                        "intervention_category": cat_name,
                        "supporting_indicators": str(orow["supporting_indicators"]),
                        "observed_values": str(orow["observed_values"]),
                        "observation_years": str(orow["observation_years"]),
                        "evidence_signal_score": float(orow["evidence_signal_score"]),
                        "evidence_strength_label": str(orow["evidence_strength_label"]),
                        "evi_score_context": float(erow["evi_primary_score"])
                        if pd.notna(erow["evi_primary_score"])
                        else np.nan,
                        "evi_coverage_context": str(erow["evi_coverage_status"]),
                        "resource_type": str(optimization_result.get("resource_type", "None assigned")),
                        "allocated_quantity": np.nan,
                        "allocation_share_pct": np.nan,
                        "unit": str(optimization_result.get("unit", "")),
                        "selected_rank": int(orow["category_rank"]),
                        "allocation_status": m_row["allocation_coverage_status"],
                        "source_contribution_status": str(
                            optimization_result.get("source_contribution_status", "none")
                        ),
                        "selected_but_unfunded": bool(is_sel_unfunded),
                        "limitations_and_disclaimer": (
                            f"{orow['disclaimer']} | {erow['analytical_warnings']}"
                        ),
                    }
                )

    return {
        "country": str(erow["country"]),
        "iso3": iso_clean,
        "subregion": str(erow["subregion"]),
        "evi_score_context": float(erow["evi_primary_score"])
        if pd.notna(erow["evi_primary_score"])
        else np.nan,
        "evi_category_context": str(erow["evi_category"]),
        "evi_coverage_context": str(erow["evi_coverage_status"]),
        "allocation_coverage_status": str(m_row["allocation_coverage_status"]),
        "allocation_display": str(m_row["allocation_display"]),
        "allocation_share_pct": m_row["allocation_share_pct"],
        "selected_but_unfunded": bool(m_row["allocation_coverage_status"] == "Selected but Unfunded"),
        "records": country_records,
        "limitations_and_disclaimer": str(erow["analytical_warnings"]),
    }


def load_opportunities_from_project(
    project_root: Path,
    filtered_out_isos: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    data = load_country_analysis_data(project_root)
    return collect_and_rank_opportunities_by_category(data, filtered_out_isos=filtered_out_isos)