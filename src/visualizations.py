"""
EduRescue - Phase 6 Visualizations Module
Builds interactive Plotly figures for the Africa Education Vulnerability Index (EVI) dashboard.
Uses validated Phase 4 GeoJSON boundaries (properties.iso_a3) and Phase 5 EVI outputs.
Missing EVI values are rendered in neutral grey and are never treated as zero.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go


MISSING_COLOR = "#D0D0D0"
FILTERED_OUT_COLOR = "#EAEAEA"
LON_RANGE = [-27, 62]
LAT_RANGE = [-37, 39]

CATEGORY_COLORS: Dict[str, str] = {
    "Critical Vulnerability": "#8B0000",
    "High Vulnerability": "#E65100",
    "Moderate Vulnerability": "#F9A825",
    "Lower Vulnerability": "#2E7D32",
    "Insufficient Data": MISSING_COLOR,
}

CATEGORY_ORDER = [
    "Critical Vulnerability",
    "High Vulnerability",
    "Moderate Vulnerability",
    "Lower Vulnerability",
    "Insufficient Data",
]


def _fmt_year(val: Any) -> str:
    """Format year values safely for hover tooltips."""
    if pd.isna(val):
        return "N/A"
    return str(int(float(val)))


def _build_hover_text(df: pd.DataFrame, filtered_isos: set[str] | None = None) -> pd.Series:
    """
    Build rich, transparent hover tooltips for every GeoJSON feature.
    Preserves actual data status even when a scored country is dimmed by an active filter.
    """
    texts = []
    for _, row in df.iterrows():
        iso = row["iso3"]
        has_score = pd.notna(row["evi_primary_score"])
        is_excluded_by_filter = filtered_isos is not None and iso not in filtered_isos

        filter_banner = (
            "<b>Filter Status:</b> Excluded by active sidebar filter (actual data shown below)<br>"
            if is_excluded_by_filter
            else ""
        )

        score_str = (
            f"{float(row['evi_primary_score']):.2f} / 100"
            if has_score
            else "Insufficient Data (Not Scored)"
        )
        rank_2of2 = (
            f"#{int(row['evi_rank_complete_2of2'])}"
            if pd.notna(row["evi_rank_complete_2of2"])
            else "N/A (Partial or Missing)"
        )
        yr_span = (
            f"{_fmt_year(row['evi_year_min'])}–{_fmt_year(row['evi_year_max'])} ({row['temporal_compatibility']})"
            if pd.notna(row["evi_year_min"])
            else "No valid indicator years"
        )
        lays_str = (
            f"{float(row['lays']):.2f} yrs ({_fmt_year(row['lays_year'])})"
            if pd.notna(row["lays"])
            else "Missing"
        )
        gender_str = (
            f"{float(row['gender_inequality_score']):.2f} / 100 ({int(row['gender_levels_available'])}/3 levels)"
            if pd.notna(row["gender_inequality_score"])
            else "Missing"
        )
        oos_str = (
            f"{int(round(float(row['oos_children_total_context_count']))):,} children ({_fmt_year(row['oos_children_total_year'])}) [raw count, not a rate]"
            if pd.notna(row["oos_children_total_context_count"])
            else "Missing"
        )

        hover = (
            f"<b>{row['country']} ({iso})</b><br>"
            f"{filter_banner}"
            f"Subregion: {row['subregion']} | Type: {row['feature_type']}<br>"
            f"<b>Provisional EVI Score:</b> {score_str}<br>"
            f"<b>Category:</b> {row['evi_category']}<br>"
            f"<b>Coverage:</b> {row['evi_coverage_status']}<br>"
            f"<b>Complete 2/2 Rank:</b> {rank_2of2}<br>"
            f"<b>Learning (LAYS):</b> {lays_str}<br>"
            f"<b>Gender Inequality Score:</b> {gender_str}<br>"
            f"<b>Component Years:</b> {yr_span}<br>"
            f"<b>OOS Context Volume:</b> {oos_str}<br>"
            f"<i>Constructed provisional index — not an official ranking</i>"
        )
        texts.append(hover)
    return pd.Series(texts, index=df.index)


def build_evi_choropleth(
    evi_df: pd.DataFrame,
    geojson: Dict[str, Any],
    color_mode: str = "score",
    filtered_isos: set[str] | None = None,
) -> go.Figure:
    """
    Build an interactive Plotly choropleth map of Africa using custom_geo.json
    and properties.iso_a3.
    - Genuinely missing EVI rows (NaN) are plotted on a dedicated 'Insufficient Data' grey trace
      and are never treated as 0.
    - Scored countries excluded by active filters are plotted on a separate dimmed trace
      ('Filtered Out (Scored)') while retaining their true data status in hover text.
    - All 54 African boundaries remain visible at all times.
    """
    df = evi_df.copy()
    df["hover_text"] = _build_hover_text(df, filtered_isos=filtered_isos)

    if filtered_isos is not None:
        in_filter = df["iso3"].isin(filtered_isos)
    else:
        in_filter = pd.Series(True, index=df.index)

    has_score = df["evi_primary_score"].notna()

    # Three mutually exclusive groups across all 54 features:
    missing_df = df[~has_score].copy()
    filtered_out_scored_df = df[has_score & (~in_filter)].copy()
    scored_active_df = df[has_score & in_filter].copy()

    fig = go.Figure()

    # 1. Genuinely Missing / Insufficient Data countries (always grey, never 0)
    if not missing_df.empty:
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=missing_df["iso3"],
                featureidkey="properties.iso_a3",
                z=[0] * len(missing_df),
                colorscale=[[0.0, MISSING_COLOR], [1.0, MISSING_COLOR]],
                showscale=False,
                marker_line_color="#666666",
                marker_line_width=0.7,
                text=missing_df["hover_text"],
                hoverinfo="text",
                name="Insufficient Data",
                showlegend=True,
            )
        )

    # 2. Scored countries excluded by active sidebar filters (dimmed separately, true hover preserved)
    if not filtered_out_scored_df.empty:
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=filtered_out_scored_df["iso3"],
                featureidkey="properties.iso_a3",
                z=[0] * len(filtered_out_scored_df),
                colorscale=[[0.0, FILTERED_OUT_COLOR], [1.0, FILTERED_OUT_COLOR]],
                showscale=False,
                marker_line_color="#999999",
                marker_line_width=0.6,
                text=filtered_out_scored_df["hover_text"],
                hoverinfo="text",
                name="Filtered Out (Scored)",
                showlegend=True,
            )
        )

    # 3. Active scored countries
    if not scored_active_df.empty:
        if color_mode == "category":
            for cat in CATEGORY_ORDER:
                if cat == "Insufficient Data":
                    continue
                sub = scored_active_df[scored_active_df["evi_category"] == cat]
                if sub.empty:
                    continue
                color = CATEGORY_COLORS[cat]
                fig.add_trace(
                    go.Choropleth(
                        geojson=geojson,
                        locations=sub["iso3"],
                        featureidkey="properties.iso_a3",
                        z=sub["evi_primary_score"],
                        colorscale=[[0.0, color], [1.0, color]],
                        showscale=False,
                        marker_line_color="#333333",
                        marker_line_width=0.8,
                        text=sub["hover_text"],
                        hoverinfo="text",
                        name=cat,
                        showlegend=True,
                    )
                )
        else:
            fig.add_trace(
                go.Choropleth(
                    geojson=geojson,
                    locations=scored_active_df["iso3"],
                    featureidkey="properties.iso_a3",
                    z=scored_active_df["evi_primary_score"],
                    zmin=0,
                    zmax=100,
                    colorscale=[
                        [0.0, "#2E7D32"],
                        [0.45, "#F9A825"],
                        [0.65, "#E65100"],
                        [1.0, "#8B0000"],
                    ],
                    colorbar=dict(
                        title="Provisional EVI<br>(0–100)",
                        thickness=15,
                        len=0.65,
                        x=0.98,
                    ),
                    marker_line_color="#333333",
                    marker_line_width=0.8,
                    text=scored_active_df["hover_text"],
                    hoverinfo="text",
                    name="Scored Countries (Active Filter)",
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
                "Africa Education Vulnerability Index (Provisional Analytical Index)<br>"
                "<sup>Dark Grey = Insufficient Data (never treated as 0) | "
                "Light Grey = Excluded by Filter | Excludes unmapped polygons (MUS, SYC)</sup>"
            ),
            x=0.01,
            font=dict(size=15),
        ),
        margin=dict(l=0, r=0, t=58, b=10),
        height=560,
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


def build_category_breakdown_chart(evi_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing country counts across EVI vulnerability categories for the supplied DataFrame."""
    counts = (
        evi_df["evi_category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["evi_category", "countries"]

    fig = go.Figure(
        go.Bar(
            x=counts["evi_category"],
            y=counts["countries"],
            marker_color=[CATEGORY_COLORS[c] for c in counts["evi_category"]],
            text=counts["countries"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Filtered Features by EVI Category (n = {len(evi_df)})",
        xaxis_title="",
        yaxis_title="Number of Features",
        yaxis=dict(range=[0, max(int(counts["countries"].max()) + 4, 6)]),
        margin=dict(l=20, r=20, t=45, b=20),
        height=330,
    )
    return fig


def build_component_comparison_chart(evi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """
    Grouped horizontal bar chart comparing Learning Vulnerability and Gender Inequality
    for the top-N scored countries sorted explicitly by evi_primary_score descending
    (with iso3 ascending as deterministic tie-breaker).
    Missing component values remain None and are never filled with zero.
    """
    scored = evi_df[evi_df["evi_primary_score"].notna()].copy()
    scored = scored.sort_values(
        by=["evi_primary_score", "iso3"],
        ascending=[False, True],
    ).head(top_n)

    # Reverse row order so the highest-scoring country appears at the top of the horizontal bar chart
    plot_df = scored.iloc[::-1].copy()

    learning_vals = [float(v) if pd.notna(v) else None for v in plot_df["learning_vulnerability"]]
    gender_vals = [float(v) if pd.notna(v) else None for v in plot_df["gender_inequality_score"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=plot_df["country"],
            x=learning_vals,
            name="Learning Vulnerability (Inverted LAYS)",
            orientation="h",
            marker_color="#1565C0",
            hovertemplate="%{y}<br>Learning Vulnerability: %{x:.2f} / 100<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=plot_df["country"],
            x=gender_vals,
            name="Gender Inequality (Same-Year Pairs)",
            orientation="h",
            marker_color="#AD1457",
            hovertemplate="%{y}<br>Gender Inequality: %{x:.2f} / 100<extra></extra>",
        )
    )

    fig.update_layout(
        title=(
            f"Component Comparison — Top {len(plot_df)} Filtered Countries "
            f"(Ranked by Primary EVI Descending; Missing Components Omitted)"
        ),
        barmode="group",
        xaxis_title="Normalised Component Score (0–100, higher = higher vulnerability)",
        xaxis=dict(range=[0, 105]),
        yaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=20, t=68, b=30),
        height=max(360, len(plot_df) * 28 + 115),
    )
    return fig


def build_sensitivity_comparison_chart(sens_row: pd.Series) -> go.Figure:
    """
    Bar chart comparing Primary EVI against alternative sensitivity scenarios for one country.
    Missing scenarios are omitted as gaps (None, never 0.0) and explicitly annotated as 'N/A'.
    """
    scenarios = [
        ("Primary EVI (55.6% Learn / 44.4% Gender)", sens_row.get("evi_primary_score")),
        ("Proxy 3-Dim (+No Formal Edu Share)", sens_row.get("scenario_proxy_3dim_score")),
        ("Equal Weights (50% / 50%)", sens_row.get("scenario_equal_50_50_score")),
        ("Learning-Heavy (70% / 30%)", sens_row.get("scenario_learning_heavy_70_30_score")),
        ("Gender-Heavy (30% / 70%)", sens_row.get("scenario_gender_heavy_30_70_score")),
        ("Post-2010 Gender Pairs Only", sens_row.get("scenario_recent_gender_post2010_score")),
    ]
    labels = [s[0] for s in scenarios]
    y_vals = [float(s[1]) if pd.notna(s[1]) else None for s in scenarios]
    text_labels = [f"{v:.2f}" if v is not None else "" for v in y_vals]
    colors = ["#0D47A1", "#6A1B9A", "#00838F", "#2E7D32", "#EF6C00", "#455A64"]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=y_vals,
            marker_color=colors,
            text=text_labels,
            textposition="outside",
            hovertemplate="%{x}<br>Scenario Score: %{y:.2f} / 100<extra></extra>",
        )
    )

    # Explicitly label missing scenarios as N/A without plotting a 0 bar
    for lbl, val in zip(labels, y_vals):
        if val is None:
            fig.add_annotation(
                x=lbl,
                y=6.0,
                text="N/A<br>(Missing)",
                showarrow=False,
                font=dict(size=11, color="#666666"),
            )

    fig.update_layout(
        title=f"Sensitivity Scenarios — {sens_row['country']} ({sens_row['iso3']})",
        yaxis_title="Scenario Score (0–100)",
        yaxis=dict(range=[0, 112]),
        xaxis_tickangle=-20,
        margin=dict(l=20, r=20, t=45, b=40),
        height=350,
    )
    return fig