"""Vector GIS tools over data/processed/vector/<SRC>__<layer>.parquet (GeoParquet, original CRS, unrepaired).

Conventions:
- Geometry is never repaired or simplified here. `validity()` reports problems instead.
- Planar measures need an explicit projected CRS (e.g. EPSG:27700 for Britain); pass it.
- Geodesic measures (WGS84 ellipsoid) are available for lon/lat data.
"""
from __future__ import annotations

import math
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely import make_valid  # noqa: F401  (exposed for explicit, question-requested repair only)
from shapely.geometry import Point
from shapely.validation import explain_validity

from .core import Evidence, ToolResult, processed, src_file

GEOD = Geod(ellps="WGS84")


def layers(source_id: str) -> list[str]:
    return sorted(p.stem.split("__", 1)[1] for p in processed("vector").glob(f"{source_id}__*.parquet"))


@lru_cache(maxsize=32)
def load(source_id: str, layer: str | None = None) -> gpd.GeoDataFrame:
    """Load a layer (the only one, or the one whose name contains `layer`)."""
    files = sorted(processed("vector").glob(f"{source_id}__*.parquet"))
    if layer:
        files = [f for f in files if layer in f.stem]
    if len(files) != 1:
        raise LookupError(f"{source_id}: {len(files)} layers match {layer!r}: {[f.stem for f in files]}")
    return gpd.read_parquet(files[0])


def feature(source_id: str, layer: str | None = None, **where) -> gpd.GeoDataFrame:
    """Features matching attribute equality filters, compared as text: feature(SRC, reference='1912/A1')."""
    g = load(source_id, layer)
    m = pd.Series(True, index=g.index)
    for k, v in where.items():
        m &= g[k].astype(str) == str(v)
    return g[m]


def _feat_ev(source_id, row, key=None, claim=""):
    loc = f"{src_file(source_id)}, " + (f"properties.{key}={row[key]}" if key else f"feature {int(row['_fid'])}")
    return Evidence(source_id, loc, claim)


def area(source_id: str, crs, key: str | None = None, unit: str = "m2", layer=None, **where) -> ToolResult:
    """Planar area of the selected feature(s) after transforming to `crs` (geometry otherwise unchanged)."""
    g = feature(source_id, layer, **where)
    if g.empty:
        raise LookupError(f"no feature matches {where}")
    a = g.to_crs(crs).area
    total = float(a.sum())
    div = {"m2": 1, "ha": 1e4, "km2": 1e6}[unit]
    ev = [_feat_ev(source_id, r, key or (next(iter(where)) if where else None), f"area {v / div:.6g} {unit}")
          for (_, r), v in zip(g.iterrows(), a)]
    notes = [f"planar area in {crs}; geometry not repaired"]
    if "_valid" in g and not g["_valid"].all():
        notes.append("WARNING: selection contains invalid geometry")
    return ToolResult(total / div, unit, ev, notes, data=g.assign(area_m2=a.values))


def geodesic_area(geom) -> float:
    """Ellipsoidal area (m²) of a lon/lat geometry."""
    return abs(GEOD.geometry_area_perimeter(geom)[0])


def geodesic_distance(lon1, lat1, lon2, lat2) -> float:
    return GEOD.inv(lon1, lat1, lon2, lat2)[2]


def within_radius(gdf: gpd.GeoDataFrame, lon: float, lat: float, radius_m: float) -> gpd.GeoDataFrame:
    """Point features within a WGS84 geodesic radius (gdf in lon/lat); adds `dist_m`, sorted nearest first."""
    g = gdf.to_crs(4326) if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf
    d = GEOD.inv(np.full(len(g), lon), np.full(len(g), lat), g.geometry.x.values, g.geometry.y.values)[2]
    out = gdf.assign(dist_m=d)
    return out[out.dist_m <= radius_m].sort_values("dist_m")


def circle_overlap_area(r1: float, r2: float, d: float) -> float:
    """Exact lens area of two circles with radii r1, r2 and centre distance d (same units)."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = r1 ** 2 * math.acos((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1))
    a2 = r2 ** 2 * math.acos((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2))
    a3 = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return a1 + a2 - a3


def validity(source_id: str, layer=None) -> ToolResult:
    """Invalid / empty / null geometries with the GEOS reason. Nothing is repaired."""
    g = load(source_id, layer)
    nulls = int(g.geometry.isna().sum())
    empty = int(g.geometry.is_empty.sum())
    bad = g[g.geometry.notna() & ~g.geometry.is_valid]
    reasons = bad.geometry.map(explain_validity).value_counts().to_dict()
    return ToolResult(len(bad), "invalid features",
                      [Evidence(source_id, f"{src_file(source_id)}, feature {int(f)}") for f in bad["_fid"].head(20)],
                      [f"null geometries: {nulls}", f"empty geometries: {empty}"], data={"reasons": reasons, "rows": bad})


def bbox_filter(gdf: gpd.GeoDataFrame, minx, miny, maxx, maxy, inclusive: bool = True) -> gpd.GeoDataFrame:
    """Features whose geometry intersects (or, for points, lies in) a coordinate box in the layer's own CRS."""
    from shapely.geometry import box
    b = box(minx, miny, maxx, maxy)
    return gdf[gdf.geometry.intersects(b) if inclusive else gdf.geometry.within(b)]


def summary(source_id: str, layer=None) -> str:
    """Short description for prompts: CRS, feature count, geometry types, columns, bounds."""
    g = load(source_id, layer)
    return (f"[{src_file(source_id)}] {len(g)} features · CRS {g.crs.to_string() if g.crs else None} · "
            f"types {g.geom_type.value_counts().to_dict()} · bounds {np.round(g.total_bounds, 4).tolist()}\n"
            f"columns: {[c for c in g.columns if c not in ('geometry',)]}")


def points_from_xy(df: pd.DataFrame, x: str, y: str, crs) -> gpd.GeoDataFrame:
    """Build points from text X/Y columns (blank -> missing geometry, not zero)."""
    xs, ys = pd.to_numeric(df[x], errors="coerce"), pd.to_numeric(df[y], errors="coerce")
    geom = [Point(a, b) if pd.notna(a) and pd.notna(b) else None for a, b in zip(xs, ys)]
    return gpd.GeoDataFrame(df, geometry=geom, crs=crs)
