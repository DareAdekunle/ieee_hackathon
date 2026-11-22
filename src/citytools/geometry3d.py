"""3D building tools: 3D BAG CityJSON pages and the Helsinki CityGML/OSM graph (SQLite).

3D BAG (pack guide): each response page has its own CityJSON header/transform and feature array; count each
distinct Building once across pages; page counters (numberMatched/Returned) are not the feature array.
Area = coordinate-derived 3D ring surface area (exterior minus holes), via Newell's method.

Helsinki graph (pack guide): open read-only; exact label membership (Building ≠ OsmBuilding ≠ OsmFeature);
JSON columns are text; follow outgoing edges; ring pos_list = "x y z x y z …" in EPSG:3879 metres.
"""
from __future__ import annotations

import json
import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd

from .core import Evidence, ToolResult, src_file, src_path


# ---------------------------------------------------------------------------- geometry helpers
def ring_area_3d(pts: np.ndarray) -> float:
    """Planar area of a (closed or open) 3D ring using Newell's normal."""
    p = np.asarray(pts, float)
    if len(p) < 3:
        return 0.0
    q = np.roll(p, -1, axis=0)
    n = np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                  np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                  np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])
    return 0.5 * float(np.linalg.norm(n))


def surface_area_3d(rings: list[np.ndarray]) -> float:
    """Exterior ring area minus interior rings (holes)."""
    if not rings:
        return 0.0
    return ring_area_3d(rings[0]) - sum(ring_area_3d(r) for r in rings[1:])


def normal_slope_azimuth(ring: np.ndarray) -> tuple[float, float]:
    """Slope (degrees from horizontal) and azimuth (degrees clockwise from north) of a surface's normal."""
    p = np.asarray(ring, float); q = np.roll(p, -1, axis=0)
    n = np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                  np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                  np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])
    n = n / np.linalg.norm(n)
    slope = float(np.degrees(np.arccos(abs(n[2]))))
    az = float((np.degrees(np.arctan2(n[0], n[1])) + 360) % 360)
    return slope, az


# ---------------------------------------------------------------------------- 3D BAG
@lru_cache(maxsize=8)
def _page(source_id: str) -> dict:
    return json.load(open(src_path(source_id), encoding="utf-8"))


def bag_surfaces(source_ids, lod: str = "2.2", surface_types=("RoofSurface",)) -> pd.DataFrame:
    """One row per semantic surface across pages, each Building counted once (first page wins).

    Columns: building_id, part_id, source_id, feature, surface_index, type, area_m2 (3D), and the semantic
    surface's own attributes (e.g. b3_hellingshoek slope, b3_azimut azimuth).
    """
    rows, seen = [], {}
    for sid in np.atleast_1d(source_ids):
        d = _page(sid)
        tf = d["metadata"]["transform"]
        scale, trans = np.array(tf["scale"]), np.array(tf["translate"])
        for fi, feat in enumerate(d["features"]):
            verts = np.asarray(feat["vertices"], float) * scale + trans
            for oid, obj in feat["CityObjects"].items():
                bid = (obj.get("parents") or [oid])[0]
                if obj.get("type") == "Building":
                    continue
                if bid in seen and seen[bid] != sid:
                    continue                     # same building already read from an earlier page
                seen.setdefault(bid, sid)
                for g in obj.get("geometry", []):
                    if str(g.get("lod")) != lod:
                        continue
                    sem = g.get("semantics", {})
                    surfaces, values = sem.get("surfaces", []), sem.get("values", [])
                    shells = g["boundaries"] if g["type"] == "Solid" else [g["boundaries"]]
                    vals = values if g["type"] == "Solid" else [values]
                    for si, shell in enumerate(shells):
                        for k, surf in enumerate(shell):
                            idx = vals[si][k] if vals and vals[si] is not None else None
                            s = surfaces[idx] if idx is not None else {}
                            if surface_types and s.get("type") not in surface_types:
                                continue
                            rings = [verts[r] for r in surf]
                            rec = {"building_id": bid, "part_id": oid, "source_id": sid, "feature": fi,
                                   "surface_index": k, "type": s.get("type"), "area_m2": surface_area_3d(rings)}
                            rec.update({kk: vv for kk, vv in s.items() if kk != "type"})
                            rows.append(rec)
    return pd.DataFrame(rows)


def bag_buildings(source_ids) -> pd.DataFrame:
    """Distinct Building objects across pages with their attributes and the page they came from."""
    rows, seen = [], set()
    for sid in np.atleast_1d(source_ids):
        d = _page(sid)
        for fi, feat in enumerate(d["features"]):
            for oid, obj in feat["CityObjects"].items():
                if obj.get("type") == "Building" and oid not in seen:
                    seen.add(oid)
                    rows.append({"building_id": oid, "source_id": sid, "feature": fi, **(obj.get("attributes") or {})})
    return pd.DataFrame(rows)


def bag_page_counters(source_id: str) -> dict:
    d = _page(source_id)
    return {"numberMatched": d.get("numberMatched"), "numberReturned": d.get("numberReturned"),
            "features_in_array": len(d.get("features", [])), "crs": d["metadata"].get("metadata", {}).get("referenceSystem")}


def bag_roof_screen(source_ids, slope=(15, 50), azimuth=(90, 180), coverage=0.55, wp_per_m2=200,
                    slope_attr="b3_hellingshoek", az_attr="b3_azimut") -> ToolResult:
    """Hypothetical PV screen: roof faces with recorded slope and azimuth inside inclusive ranges.

    Returns total screened 3D area (m²); nameplate kWp = area × coverage × Wp/m² / 1000 is in data.
    """
    s = bag_surfaces(source_ids)
    sl, az = pd.to_numeric(s.get(slope_attr), errors="coerce"), pd.to_numeric(s.get(az_attr), errors="coerce")
    m = sl.between(*slope) & az.between(*azimuth)
    sel = s[m]
    area = float(sel.area_m2.sum())
    kwp = area * coverage * wp_per_m2 / 1000
    ev = [Evidence(r.source_id, f"{src_file(r.source_id)}, {r.building_id} {r.part_id} LoD2.2 surface {r.surface_index}",
                   f"{slope_attr}={r[slope_attr]}, {az_attr}={r[az_attr]}") for _, r in sel.head(15).iterrows()]
    return ToolResult(area, "m2", ev, [f"{len(sel)} faces on {sel.building_id.nunique()} buildings",
                                       "recorded attributes used for the screen; 3D ring areas",
                                       f"coverage {coverage}, {wp_per_m2} Wp/m2 (hypothetical)"],
                      data={"faces": sel, "kWp": kwp})


# ---------------------------------------------------------------------------- Helsinki graph
def graph_con(source_id: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{src_path(source_id)}?mode=ro", uri=True)


def graph_nodes(source_id: str, label: str) -> pd.DataFrame:
    """Nodes carrying an exact label (json_each membership, not substring)."""
    q = """SELECT n.node_id, n.original_id, n.labels_json, n.properties_json
           FROM nodes n WHERE EXISTS (SELECT 1 FROM json_each(n.labels_json) j WHERE j.value = ?)"""
    with graph_con(source_id) as c:
        df = pd.read_sql_query(q, c, params=(label,))
    df["props"] = df.properties_json.map(json.loads)
    return df


def graph_edges(source_id: str, start_ids=None, relationship: str | None = None) -> pd.DataFrame:
    q, params = "SELECT * FROM edges WHERE 1=1", []
    if relationship:
        q += " AND relationship_type = ?"; params.append(relationship)
    if start_ids is not None:
        ids = list(np.atleast_1d(start_ids))
        q += f" AND start_node_id IN ({','.join('?' * len(ids))})"; params += ids
    with graph_con(source_id) as c:
        return pd.read_sql_query(q, c, params=params)


def graph_metadata(source_id: str) -> dict:
    with graph_con(source_id) as c:
        rows = c.execute("SELECT key, value_json FROM projection_metadata").fetchall()
    out = {}
    for k, v in rows:
        try:
            out[k] = json.loads(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def pos_list_area(pos_list: str) -> float:
    v = np.array(pos_list.split(), float).reshape(-1, 3)
    return ring_area_3d(v)
