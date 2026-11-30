"""EduRescue - Phase 4: GeoJSON validation.

Checks (1) feature structure and iso_a3, (2) coordinate structure, finite numbers, ranges, ring closure and
geometry types, and (3) topology (validity, overlaps, gaps). Topology needs the optional library `shapely`;
if it is not installed it is reported as NOT RUN and never silently skipped.

Nothing here changes the GeoJSON. It only reads and reports.
"""
import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GEO_PATH = ROOT / "data" / "raw" / "custom_geo.json"
ALLOWED_GEOMETRY_TYPES = {"Polygon", "MultiPolygon"}
# Generous sanity box around Africa and its islands (includes South Africa's Prince Edward Islands at about 47 S).
AFRICA_SANITY_BOX = dict(lon_min=-31.0, lon_max=64.0, lat_min=-50.0, lat_max=38.0)
# Property columns that normally carry the same ISO3 code as iso_a3 (compared for consistency, informational).
ALT_CODE_FIELDS = ["iso_a3_eh", "adm0_a3", "gu_a3", "su_a3", "brk_a3", "wb_a3"]

try:
    import shapely
    from shapely.geometry import shape
    from shapely.strtree import STRtree
    from shapely.validation import explain_validity
    HAVE_SHAPELY = True
    SHAPELY_VERSION = shapely.__version__
except Exception:  # pragma: no cover
    HAVE_SHAPELY = False
    SHAPELY_VERSION = ""


def load_geojson(path=GEO_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ coordinate helpers
def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _polygons(geometry):
    """Return a list of polygons; each polygon is a list of rings; each ring a list of positions."""
    t, c = geometry.get("type"), geometry.get("coordinates")
    if t == "Polygon":
        return [c]
    if t == "MultiPolygon":
        return list(c)
    return []


def _ring_signed_area(ring):
    """Shoelace formula. Positive = counter-clockwise (in lon/lat plane)."""
    s = 0.0
    for (x1, y1, *_), (x2, y2, *_) in zip(ring[:-1], ring[1:]):
        s += x1 * y2 - x2 * y1
    return s / 2.0


def geometry_stats(geometry):
    """Structural audit of one geometry. Never raises: malformed input is reported, not crashed on."""
    out = dict(geometry_type=geometry.get("type") if isinstance(geometry, dict) else None,
               type_allowed=False, structure_ok=True, n_polygons=0, n_rings=0, n_holes=0, n_positions=0,
               nonnumeric_positions=0, nonfinite_positions=0, bad_position_length=0,
               lon_out_of_range=0, lat_out_of_range=0, rings_not_closed=0, rings_too_short=0,
               rings_zero_area=0, duplicate_consecutive_positions=0,
               exterior_rings_clockwise=0, hole_rings_counterclockwise=0,
               lon_min=None, lon_max=None, lat_min=None, lat_max=None, max_ring_lon_span=None,
               outside_africa_sanity_box=False, problems="")
    problems = []
    if not isinstance(geometry, dict) or "type" not in geometry or "coordinates" not in geometry:
        out["structure_ok"] = False
        out["problems"] = "geometry missing 'type' or 'coordinates'"
        return out
    out["type_allowed"] = geometry["type"] in ALLOWED_GEOMETRY_TYPES
    if not out["type_allowed"]:
        problems.append(f"geometry type {geometry['type']} not Polygon/MultiPolygon")
    lons, lats, spans = [], [], []
    try:
        polys = _polygons(geometry)
        out["n_polygons"] = len(polys)
        for poly in polys:
            if not isinstance(poly, list) or not poly:
                out["structure_ok"] = False
                problems.append("empty or malformed polygon")
                continue
            for ri, ring in enumerate(poly):
                out["n_rings"] += 1
                out["n_holes"] += int(ri > 0)
                if not isinstance(ring, list):
                    out["structure_ok"] = False
                    problems.append("ring is not a list")
                    continue
                if len(ring) < 4:
                    out["rings_too_short"] += 1
                if ring and ring[0] != ring[-1]:
                    out["rings_not_closed"] += 1
                good = []
                for pos in ring:
                    out["n_positions"] += 1
                    if not isinstance(pos, list) or len(pos) < 2 or len(pos) > 3:
                        out["bad_position_length"] += 1
                        continue
                    if not all(_is_number(v) for v in pos):
                        out["nonnumeric_positions"] += 1
                        continue
                    if not all(math.isfinite(v) for v in pos):
                        out["nonfinite_positions"] += 1
                        continue
                    lon, lat = pos[0], pos[1]
                    out["lon_out_of_range"] += int(not -180 <= lon <= 180)
                    out["lat_out_of_range"] += int(not -90 <= lat <= 90)
                    lons.append(lon)
                    lats.append(lat)
                    good.append(pos)
                out["duplicate_consecutive_positions"] += sum(1 for a, b in zip(good[:-1], good[1:]) if a == b)
                if len(good) >= 4:
                    a = _ring_signed_area(good)
                    if a == 0:
                        out["rings_zero_area"] += 1
                    elif ri == 0 and a < 0:
                        out["exterior_rings_clockwise"] += 1
                    elif ri > 0 and a > 0:
                        out["hole_rings_counterclockwise"] += 1
                if good:
                    spans.append(max(p[0] for p in good) - min(p[0] for p in good))
    except Exception as exc:  # malformed nesting
        out["structure_ok"] = False
        problems.append(f"coordinate nesting error: {exc}")
    if lons:
        out.update(lon_min=min(lons), lon_max=max(lons), lat_min=min(lats), lat_max=max(lats),
                   max_ring_lon_span=max(spans))
        b = AFRICA_SANITY_BOX
        out["outside_africa_sanity_box"] = not (b["lon_min"] <= min(lons) and max(lons) <= b["lon_max"]
                                                 and b["lat_min"] <= min(lats) and max(lats) <= b["lat_max"])
    return {**out, "problems": "; ".join(problems)}


# ------------------------------------------------------------------ feature-level audit
def audit_features(gj, master_iso3=None):
    """One row per feature: structure, iso_a3 validity and geometry statistics."""
    master_iso3 = set(master_iso3) if master_iso3 is not None else set()
    rows, seen = [], {}
    for idx, ft in enumerate(gj.get("features", [])):
        props = ft.get("properties") if isinstance(ft, dict) else None
        props = props if isinstance(props, dict) else {}
        iso = props.get("iso_a3")
        seen[iso] = seen.get(iso, 0) + 1
        geom = ft.get("geometry") if isinstance(ft, dict) else None
        g = geometry_stats(geom if isinstance(geom, dict) else {})
        alt = {k: props.get(k) for k in ALT_CODE_FIELDS}
        alt_diff = [f"{k}={v}" for k, v in alt.items() if v != iso]
        row = dict(
            feature_index=idx, iso_a3=iso, name_en=props.get("name_en"),
            is_feature_object=isinstance(ft, dict) and ft.get("type") == "Feature",
            has_properties=bool(props), has_geometry=isinstance(geom, dict),
            iso_a3_is_string=isinstance(iso, str), iso_a3_format_ok=bool(isinstance(iso, str) and re.fullmatch(r"[A-Z]{3}", iso)),
            iso_a3_not_placeholder=iso not in (None, "-99", "", "-1"),
            iso_a3_in_phase3_master=(iso in master_iso3) if master_iso3 else None,
            other_code_fields_differ_from_iso_a3="; ".join(alt_diff),
            continent=props.get("continent"), **g)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["iso_a3_unique"] = df.iso_a3.map(lambda c: seen.get(c, 0) == 1)
    return df


def feature_pass(df):
    """Boolean per feature: every hard check passes. (Orientation, duplicates and the Africa box are informational.)"""
    return (df.is_feature_object & df.has_properties & df.has_geometry & df.iso_a3_is_string & df.iso_a3_format_ok
            & df.iso_a3_not_placeholder & df.iso_a3_unique & df.type_allowed & df.structure_ok
            & (df.nonnumeric_positions == 0) & (df.nonfinite_positions == 0) & (df.bad_position_length == 0)
            & (df.lon_out_of_range == 0) & (df.lat_out_of_range == 0) & (df.rings_not_closed == 0)
            & (df.rings_too_short == 0) & (df.rings_zero_area == 0)
            & (df.iso_a3_in_phase3_master.fillna(True)))


# ------------------------------------------------------------------ topology (needs shapely)
def topology_audit(gj, overlap_tolerance_deg2=1e-6, gap_min_area_deg2=1e-4):
    """Validity per feature, overlaps between features, and gaps (holes in the union). Needs shapely.

    Returns (validity_df, overlaps_df, gaps_df, status_text). If shapely is missing, returns empty tables and a
    clear NOT RUN status - topology is then reported as unverified, never as passed.
    """
    if not HAVE_SHAPELY:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                "NOT RUN: the optional library 'shapely' is not installed (pip install shapely). "
                "Topology is therefore UNVERIFIED.")
    geoms, rows = {}, []
    for ft in gj["features"]:
        iso = ft["properties"]["iso_a3"]
        g = shape(ft["geometry"])
        geoms[iso] = g
        rows.append(dict(iso_a3=iso, name_en=ft["properties"]["name_en"], is_valid=bool(g.is_valid),
                         validity_reason="Valid Geometry" if g.is_valid else explain_validity(g),
                         is_empty=bool(g.is_empty), area_deg2=g.area, n_parts=len(g.geoms) if hasattr(g, "geoms") else 1))
    validity = pd.DataFrame(rows)

    # overlaps
    isos = list(geoms)
    tree = STRtree([geoms[i] for i in isos])
    ov = []
    for i, iso in enumerate(isos):
        for j in tree.query(geoms[iso]):
            if j <= i:
                continue
            a, b = geoms[iso], geoms[isos[j]]
            try:
                inter = a.intersection(b)
            except Exception as exc:  # invalid geometry can make shapely raise
                ov.append(dict(iso_a=iso, iso_b=isos[j], overlap_area_deg2=None, relation=f"could not compute: {exc}"))
                continue
            if inter.area > overlap_tolerance_deg2:
                ov.append(dict(iso_a=iso, iso_b=isos[j], overlap_area_deg2=inter.area, relation="OVERLAP"))
    overlaps = pd.DataFrame(ov, columns=["iso_a", "iso_b", "overlap_area_deg2", "relation"])

    # gaps = interior holes of the union of all features (open sea is NOT a gap because it is outside)
    gap_rows = []
    try:
        union = shapely.union_all([g if g.is_valid else shapely.make_valid(g) for g in geoms.values()])
        polys = list(union.geoms) if hasattr(union, "geoms") else [union]
        for p in polys:
            for ring in p.interiors:
                from shapely.geometry import Polygon
                hole = Polygon(ring)
                if hole.area >= gap_min_area_deg2:
                    c = hole.representative_point()
                    near = sorted(geoms, key=lambda k: geoms[k].distance(hole))[:3]
                    gap_rows.append(dict(area_deg2=hole.area, lon=c.x, lat=c.y, nearest_features=" ".join(near)))
    except Exception as exc:
        gap_rows.append(dict(area_deg2=None, lon=None, lat=None, nearest_features=f"gap analysis failed: {exc}"))
    gaps = pd.DataFrame(gap_rows, columns=["area_deg2", "lon", "lat", "nearest_features"])
    return validity, overlaps, gaps, f"RUN with shapely {SHAPELY_VERSION}"
