"""EduRescue - Phase 4: Plotly choropleth maps built from the REAL Phase 3 observations and the REAL GeoJSON.

Rules enforced here (approved Phase 4 requirements):
* An exact-year map shows ONE year only. Countries with no observation in that year are MISSING (grey), not zero.
* A latest-observation map lets countries have different years, and prints each country's actual year on the map and
  in the hover text. It never claims the values describe a common year.
* A genuine reported zero (value == 0) gets its own colour and legend entry; it is never mixed with missing.
* pre_primary_age_UNVERIFIED can only be drawn as a clearly labelled diagnostic.
* Mauritius (MUS) and Seychelles (SYC) have no polygon: they are NOT drawn, their values are written in the footnote.
* Nothing is interpolated, filled, smoothed or combined. No EVI, no ranking.

The base layer is hidden (visible=False), so the only things drawn are the GeoJSON polygons.
"""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

ZERO_COLOR = "#D81B60"      # genuine zero (magenta - not on the Viridis/Oranges scales)
MISSING_COLOR = "#D0D0D0"   # no observation
LON_RANGE, LAT_RANGE = [-27, 62], [-37, 39]   # viewport (South Africa's far-south Prince Edward Islands fall outside it)
UNVERIFIED_ID = "pre_primary_age_UNVERIFIED"


@dataclass(frozen=True)
class MapSpec:
    map_id: str
    mode: str                      # "exact_year" or "latest"
    indicator_id: str
    year: Optional[int] = None     # only for exact_year
    purpose: str = ""

    @property
    def file_stem(self):
        suffix = f"year{self.year}" if self.mode == "exact_year" else "latest"
        unv = "_UNVERIFIED" if self.indicator_id == UNVERIFIED_ID else ""
        return f"{self.map_id}_{self.indicator_id}_{suffix}{unv}"


# ---- the maps produced in Phase 4 (all are built from real data; nothing is synthetic) ----
EXACT_YEAR_MAPS = [
    MapSpec("E01", "exact_year", "lays", 2020, "Most recent common year for LAYS (44 countries)"),
    MapSpec("E02", "exact_year", "lays", 2010, "Historical exact year with many missing countries (23 observed)"),
    MapSpec("E03", "exact_year", "no_formal_education_share", 2015, "Historical exact year, share indicator"),
    MapSpec("E04", "exact_year", "no_formal_education_share", 2020, "Same indicator, different exact year (compare E03)"),
    MapSpec("E05", "exact_year", "net_enrolment_primary_female", 2000, "Exact year with partial coverage (31 countries)"),
    MapSpec("E06", "exact_year", "net_enrolment_primary_female", 1820, "Historical 1820: genuine zeros AND missing countries"),
    MapSpec("E07", "exact_year", "gross_enrolment_tertiary_female", 1900, "Historical 1900: mostly genuine zeros, 2 positive, rest missing"),
    MapSpec("E08", "exact_year", "oos_children_total", 2015, "Derived raw counts, exact year (log colour scale)"),
]


def latest_map_specs(registry):
    return [MapSpec(f"L{n:02d}", "latest", i, None, "Latest observation per country; years differ")
            for n, i in enumerate(registry.indicator_id, start=1)]


def all_map_specs(registry):
    return EXACT_YEAR_MAPS + latest_map_specs(registry)


# ---------------------------------------------------------------- helpers
def _fmt_value(v, unit):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if unit.startswith("percent"):
        return f"{v:,.1f}%"
    if unit == "years":
        return f"{v:,.2f} years"
    if unit.startswith("number"):
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def _is_count(unit):
    return unit.startswith("number")


def _label_colour_for(colorscale, frac):
    """Black or white label text, whichever reads better on the polygon colour."""
    rgb = pc.sample_colorscale(colorscale, [min(max(frac, 0.0), 1.0)], colortype="tuple")[0]
    r, g, b = [c * 255 if c <= 1 else c for c in rgb]
    return "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "white"


def select_rows(spec, long, latest):
    """Rows for this map: exactly the Phase 3 rows for one year, or the Phase 3 latest rows."""
    if spec.mode == "exact_year":
        d = long[(long.indicator_id == spec.indicator_id) & (long.year == spec.year)]
    elif spec.mode == "latest":
        d = latest[latest.indicator_id == spec.indicator_id]
    else:
        raise ValueError(f"unknown map mode {spec.mode}")
    return d[["iso3", "value", "year"]].copy()


def feature_table(spec, gj, rows, master):
    """One row per GeoJSON feature with its status: value / zero / missing. This table drives the map AND the tests."""
    m = master.set_index("iso3")
    r = rows.set_index("iso3")
    out = []
    for ft in gj["features"]:
        iso = ft["properties"]["iso_a3"]
        has = iso in r.index and pd.notna(r.loc[iso, "value"])
        val = float(r.loc[iso, "value"]) if has else None
        yr = int(r.loc[iso, "year"]) if has else None
        status = "missing" if not has else ("zero" if val == 0 else "value")
        out.append(dict(iso3=iso, country=m.country[iso], feature_type=m.feature_type[iso],
                        map_note=m.map_note.get(iso, "") if isinstance(m.map_note.get(iso, ""), str) else "",
                        status=status, value=val, observation_year=yr,
                        label_x=ft["properties"]["label_x"], label_y=ft["properties"]["label_y"]))
    return pd.DataFrame(out)


def unmapped_lines(spec, unmapped, unit):
    """Footnote text for MUS/SYC (observations exist but there is no polygon)."""
    u = unmapped[unmapped.indicator_id == spec.indicator_id]
    if spec.mode == "exact_year":
        u = u[u.year == spec.year]
    else:
        u = u.sort_values("year").groupby("iso3").tail(1)
    parts = []
    for iso, name in (("MUS", "Mauritius"), ("SYC", "Seychelles")):
        s = u[u.iso3 == iso]
        parts.append(f"{name} ({iso}): " + (f"{_fmt_value(float(s.value.iloc[0]), unit)} ({int(s.year.iloc[0])})" if len(s) else "no observation"))
    return parts


# ---------------------------------------------------------------- the map builder
def build_map(spec, gj, long, latest, unmapped, registry, master):
    """Return (figure, feature_table, meta)."""
    reg = registry.set_index("indicator_id").loc[spec.indicator_id]
    unit, label = reg["unit"], reg["label"]
    unverified = spec.indicator_id == UNVERIFIED_ID
    derived = reg["status"] == "derived"
    rows = select_rows(spec, long, latest)
    tab = feature_table(spec, gj, rows, master)
    log_scale = _is_count(unit)
    colorscale = "Oranges" if unverified else "Viridis"

    vals = tab[tab.status == "value"]
    zeros = tab[tab.status == "zero"]
    miss = tab[tab.status == "missing"]
    fig = go.Figure()
    base = dict(geojson=gj, featureidkey="properties.iso_a3", marker_line_color="#555555", marker_line_width=0.5)

    def hover(df, kind):
        if kind == "missing":
            body = ("<b>%{customdata[0]}</b> (%{customdata[1]})<br>No observation for this indicator"
                    + (" in the requested year" if spec.mode == "exact_year" else "")
                    + " in the supplied datasets<br><b>MISSING - this is not zero</b><br>%{customdata[2]}<extra></extra>")
        else:
            yr_line = "Observation year: %{customdata[3]}"
            body = ("<b>%{customdata[0]}</b> (%{customdata[1]})<br>" + label + ": %{customdata[4]}<br>" + yr_line
                    + ("<br><b>Genuine reported zero</b>" if kind == "zero" else "")
                    + ("<br><b>UNVERIFIED indicator - diagnostic only</b>" if unverified else "")
                    + ("<br>Derived: male + female" if derived else "") + "<br>%{customdata[2]}<extra></extra>")
        cd = [[r.country, r.iso3, (r.feature_type if r.feature_type == "UN member state" else r.feature_type + (". " + r.map_note if r.map_note else "")),
               r.observation_year, _fmt_value(r.value, unit)] for r in df.itertuples()]
        return body, cd

    # 1. missing (grey)
    if len(miss):
        body, cd = hover(miss, "missing")
        fig.add_trace(go.Choropleth(**base, name="missing", locations=miss.iso3, z=[0] * len(miss), customdata=cd,
                                    colorscale=[[0, MISSING_COLOR], [1, MISSING_COLOR]], showscale=False,
                                    hovertemplate=body))
    # 2. genuine zeros (magenta)
    if len(zeros):
        body, cd = hover(zeros, "zero")
        fig.add_trace(go.Choropleth(**base, name="zero", locations=zeros.iso3, z=[0] * len(zeros), customdata=cd,
                                    colorscale=[[0, ZERO_COLOR], [1, ZERO_COLOR]], showscale=False, hovertemplate=body))
    # 3. positive values (colour scale)
    if len(vals):
        body, cd = hover(vals, "value")
        z = [math.log10(v) for v in vals.value] if log_scale else list(vals.value)
        cb = dict(title=dict(text=("<b>UNVERIFIED</b><br>" if unverified else "") + _unit_title(unit, log_scale), side="top"),
                  len=0.55, thickness=16, x=0.99, xanchor="right", y=0.5)
        if log_scale:
            lo, hi = math.floor(min(z)), math.ceil(max(z))
            ticks = [t for t in range(lo, hi + 1)]
            cb.update(tickmode="array", tickvals=ticks, ticktext=[_short(10 ** t) for t in ticks])
        zmin, zmax = (min(z), max(z)) if min(z) != max(z) else ((0.0 if min(z) >= 0 and not log_scale else min(z) - 1), (max(z) if max(z) > 0 else 1.0) if not log_scale else max(z) + 1)
        fig.add_trace(go.Choropleth(**base, name="value", locations=vals.iso3, z=z, zmin=zmin, zmax=zmax, customdata=cd,
                                    colorscale=colorscale, colorbar=cb, hovertemplate=body))

    # 4. legend keys for the two special classes (dummy markers; they draw nothing on the map)
    for name, colour, n in (("Genuine zero reported (value = 0)", ZERO_COLOR, len(zeros)),
                            ("No observation (MISSING, not zero)", MISSING_COLOR, len(miss))):
        fig.add_trace(go.Scattergeo(lon=[None], lat=[None], mode="markers", name=f"{name}: {n}",
                                    marker=dict(symbol="square", size=13, color=colour, line=dict(color="#555555", width=1)),
                                    hoverinfo="skip", showlegend=True))

    # 5. year labels on latest maps (every observed country shows its own year)
    obs = tab[tab.status != "missing"]
    if spec.mode == "latest" and len(obs):
        lo_v, hi_v = (vals.value.min(), vals.value.max()) if len(vals) else (0, 1)
        txtcol = []
        for r in obs.itertuples():
            if r.status == "zero":
                txtcol.append("white")
            else:
                f = 0.5 if hi_v == lo_v else (
                    (math.log10(r.value) - math.log10(lo_v)) / (math.log10(hi_v) - math.log10(lo_v)) if log_scale and lo_v > 0 and hi_v > lo_v
                    else (r.value - lo_v) / (hi_v - lo_v))
                txtcol.append(_label_colour_for(colorscale, f))
        fig.add_trace(go.Scattergeo(lon=list(obs.label_x), lat=list(obs.label_y), mode="text", name="observation year labels",
                                    text=[str(int(y)) for y in obs.observation_year], textfont=dict(size=9, color=txtcol),
                                    hoverinfo="skip", showlegend=False))

    # ---- title and footnotes
    n_total = len(tab)
    if spec.mode == "exact_year":
        title = f"{label}<br><sup>EXACT YEAR {spec.year} only - one year for every country shown</sup>"
    else:
        title = f"{label}<br><sup>LATEST AVAILABLE OBSERVATION per country - years DIFFER by country (each country's year is printed on the map)</sup>"
    if unverified:
        title = "UNVERIFIED DIAGNOSTIC MAP - not a verified indicator<br>" + title
    notes = []
    if spec.mode == "latest" and len(obs):
        yc = obs.observation_year.astype(int).value_counts().sort_index()
        notes.append(f"Observation years range {int(yc.index.min())}-{int(yc.index.max())} ({len(yc)} different year(s): "
                     + ", ".join(f"{y}: {c}" for y, c in yc.items()) + "). Countries are NOT compared at a common year.")
    notes.append(f"{len(vals)} coloured by value | {len(zeros)} genuine zero | {len(miss)} no observation (missing) | {n_total} features. "
                 f"Source: {reg['source_file']} via Phase 3 {'latest_observations_long.csv' if spec.mode == 'latest' else 'observations_long.csv'}.")
    notes.append("Not drawn - no polygon in custom_geo.json: " + "; ".join(unmapped_lines(spec, unmapped, unit)) + ".")
    special = tab[tab.iso3.isin(["ESH", "MYT"])]
    notes.append("Non-UN-member features (labelled separately): " + "; ".join(
        f"{r.country} ({r.iso3}) {'has a value' if r.status != 'missing' else 'no data supplied'}" for r in special.itertuples()) + ".")
    if log_scale:
        notes.append("Raw counts of people, NOT rates: no age-specific population denominator exists, so larger countries show larger counts. Log colour scale.")
    if derived:
        notes.append("Derived total = male + female, only where both exist for the same year.")
    if reg["unit_status"].startswith("PROVISIONAL") or unverified:
        notes.append("Unit is PROVISIONAL (inferred from column name and value range; not verified against dataset documentation).")
    if unverified:
        notes.append("<b>UNVERIFIED: definition, unit and source of 'Pre-primary age' are not verified. Do not use for decisions.</b>")
    notes.append("White patches inside the continent are unallocated areas in the supplied GeoJSON (not missing data). Tiny island features may be hard to see.")

    fig.update_geos(visible=False, projection_type="equirectangular", lonaxis_range=LON_RANGE, lataxis_range=LAT_RANGE,
                    bgcolor="white", showframe=False)
    fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", y=0.98, yanchor="top", font=dict(size=17)),
                      width=1100, height=840, margin=dict(l=10, r=10, t=95, b=160), paper_bgcolor="white",
                      legend=dict(x=0.01, y=0.02, xanchor="left", yanchor="bottom", bgcolor="rgba(255,255,255,0.85)",
                                  bordercolor="#999999", borderwidth=1, font=dict(size=11)),
                      annotations=[dict(x=0.0, y=-0.005, xref="paper", yref="paper", xanchor="left", yanchor="top",
                                        showarrow=False, align="left", font=dict(size=10.5, color="#222222"),
                                        text="<br>".join(notes))])
    if unverified:
        fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text="UNVERIFIED", showarrow=False,
                           font=dict(size=90, color="rgba(200,0,0,0.13)"), textangle=-25)
    meta = dict(map_id=spec.map_id, mode=spec.mode, indicator_id=spec.indicator_id, year=spec.year, unverified=unverified,
                n_features=n_total, n_value=len(vals), n_zero=len(zeros), n_missing=len(miss), log_scale=log_scale,
                observation_years=sorted(set(obs.observation_year.astype(int))), title=title.replace("<br>", " | "))
    return fig, tab, meta


def _short(n):
    return {1e3: "1K", 1e4: "10K", 1e5: "100K", 1e6: "1M", 1e7: "10M", 1e8: "100M"}.get(float(n), f"{n:,.0f}")


def _unit_title(unit, log_scale):
    base = {"percent (0-100)": "percent (0-100)", "years": "years", "number of people": "number of people"}.get(unit, unit)
    return base + ("<br>(log scale)" if log_scale else "")


def write_html(fig, path):
    """Interactive map. plotly.min.js is written once next to the HTML so the maps work offline."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="directory", full_html=True, config=dict(displaylogo=False))
