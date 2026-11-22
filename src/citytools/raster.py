"""Raster tools (read on demand from data/raw/sources/*.tif).

Implements the pack conventions:
- WorldCover: native pixels, rasterio all_touched=False, nodata (0) excluded, area = sum of WGS84 geodesic
  pixel areas (not a nominal 100 m²), water included in denominators unless excluded.
- DSM/DTM (Outer Hebrides): float64, intersection of valid masks on the identical grid (no resampling),
  pixel selected when its centre is inside the polygon, support area = pixel count × native pixel size,
  inclusive thresholds, NumPy linear percentiles.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
from pyproj import Geod
from rasterio.features import geometry_mask

from .core import Evidence, ToolResult, src_file, src_path

GEOD = Geod(ellps="WGS84")

WORLDCOVER_CLASSES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
                      60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water bodies",
                      90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen"}


def info(source_id: str) -> dict:
    with rasterio.open(src_path(source_id)) as r:
        return {"file": src_file(source_id), "crs": str(r.crs), "res": r.res, "shape": (r.height, r.width),
                "bands": r.count, "dtype": r.dtypes[0], "nodata": r.nodata, "bounds": tuple(r.bounds),
                "tags": r.tags()}


@lru_cache(maxsize=8)
def _read(source_id: str, dtype: str | None = None):
    with rasterio.open(src_path(source_id)) as r:
        a = r.read(1)
        return (a.astype(dtype) if dtype else a), r.transform, r.crs, r.nodata, r.res


def _mask(geoms, transform, shape, all_touched=False) -> np.ndarray:
    """True where the pixel is selected (centre-in-polygon when all_touched=False; holes excluded)."""
    return geometry_mask(list(geoms), out_shape=shape, transform=transform, invert=True, all_touched=all_touched)


def geodesic_row_areas(transform, height: int) -> np.ndarray:
    """Area (m²) of one pixel in each row of a lon/lat grid (all pixels in a row are equal)."""
    dx, dy = transform.a, transform.e
    x0, y0 = transform.c, transform.f
    out = np.empty(height)
    for i in range(height):
        top, bot = y0 + i * dy, y0 + (i + 1) * dy
        lons = [x0, x0 + dx, x0 + dx, x0]
        lats = [top, top, bot, bot]
        out[i] = abs(GEOD.polygon_area_perimeter(lons, lats)[0])
    return out


def class_areas(source_id: str, geoms=None, geoms_crs=None, all_touched: bool = False,
                exclude_nodata: bool = True, classes: dict | None = WORLDCOVER_CLASSES,
                exclude_codes: tuple = ()) -> ToolResult:
    """Per-class pixel counts, geodesic areas (km²) and shares (%) inside optional polygons.

    geoms: shapely geometries (a GeoSeries is fine); reprojected to the raster CRS if geoms_crs differs.
    """
    a, tf, crs, nodata, _ = _read(source_id)
    sel = np.ones(a.shape, bool)
    if geoms is not None:
        import geopandas as gpd
        gs = gpd.GeoSeries(list(geoms), crs=geoms_crs or crs).to_crs(crs)
        sel = _mask(gs, tf, a.shape, all_touched)
    if exclude_nodata and nodata is not None:
        sel &= a != nodata
    for c in exclude_codes:
        sel &= a != c
    row_area = geodesic_row_areas(tf, a.shape[0]) if crs.is_geographic else np.full(a.shape[0], abs(tf.a * tf.e))
    rows = []
    for code in np.unique(a[sel]):
        m = sel & (a == code)
        rows.append({"code": int(code), "class": (classes or {}).get(int(code), str(code)),
                     "pixels": int(m.sum()), "area_km2": float((m.sum(axis=1) * row_area).sum() / 1e6)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["share_pct"] = df.area_km2 / df.area_km2.sum() * 100
    notes = [f"all_touched={all_touched}", "nodata excluded" if exclude_nodata else "nodata kept",
             "geodesic WGS84 pixel areas" if crs.is_geographic else "planar pixel areas"]
    if exclude_codes:
        notes.append(f"excluded codes {exclude_codes}")
    return ToolResult(float(df.area_km2.sum()) if not df.empty else 0.0, "km2",
                      [Evidence(source_id, f"{src_file(source_id)}, band 1 class codes")], notes, data=df)


def compare(source_a: str, source_b: str, geoms=None, geoms_crs=None, all_touched=False) -> ToolResult:
    """Cell-by-cell comparison of two categorical rasters on the same grid, over jointly valid cells.

    Returns the share (%) of jointly valid cells whose label differs, plus a transition table (from_a -> to_b)."""
    a, tf, crs, nd_a, _ = _read(source_a)
    b, tf_b, crs_b, nd_b, _ = _read(source_b)
    if a.shape != b.shape or tf != tf_b or crs != crs_b:
        raise ValueError("rasters are not on an identical grid; no resampling is performed")
    valid = np.ones(a.shape, bool)
    if nd_a is not None: valid &= a != nd_a
    if nd_b is not None: valid &= b != nd_b
    if geoms is not None:
        import geopandas as gpd
        valid &= _mask(gpd.GeoSeries(list(geoms), crs=geoms_crs or crs).to_crs(crs), tf, a.shape, all_touched)
    n = int(valid.sum())
    changed = int((valid & (a != b)).sum())
    va, vb = a[valid].astype(np.int64), b[valid].astype(np.int64)
    key = va * 1000 + vb                                    # class codes are < 1000
    k, n_k = np.unique(key, return_counts=True)
    trans = (pd.DataFrame({"from": k // 1000, "to": k % 1000, "cells": n_k})
             .pivot(index="from", columns="to", values="cells").fillna(0).astype(int))
    trans.index.name, trans.columns.name = src_file(source_a), src_file(source_b)
    return ToolResult(changed / n * 100 if n else None, "%",
                      [Evidence(source_a, f"{src_file(source_a)}, band 1"), Evidence(source_b, f"{src_file(source_b)}, band 1")],
                      [f"jointly valid cells: {n}", f"changed cells: {changed}", "share by cell count"], data=trans)


def surface_difference(dsm_id: str, dtm_id: str, geoms=None, geoms_crs=None, admissible: tuple | None = None,
                       percentiles=(50, 90, 95, 99), threshold: float | None = None) -> ToolResult:
    """DSM - DTM statistics (float64) over the intersection of valid masks and centre-selected polygon pixels.

    admissible=(0, 30) keeps only 0 <= h <= 30 (inclusive) when a question asks for the admissible statistic.
    threshold: also report the count/area of pixels with h >= threshold (inclusive).
    """
    s, tf, crs, nd_s, res = _read(dsm_id, "float64")
    t, tf2, crs2, nd_t, _ = _read(dtm_id, "float64")
    if s.shape != t.shape or tf != tf2:
        raise ValueError("DSM and DTM grids differ; no resampling is performed")
    valid = np.isfinite(s) & np.isfinite(t)
    if nd_s is not None: valid &= s != nd_s
    if nd_t is not None: valid &= t != nd_t
    if geoms is not None:
        import geopandas as gpd
        union = gpd.GeoSeries(list(geoms), crs=geoms_crs or crs).to_crs(crs).union_all()   # union before counting
        valid &= _mask([union], tf, s.shape)
    h = (s - t)[valid]
    notes = ["float64", "valid = intersection of DSM and DTM masks", "pixel-centre selection, holes excluded"]
    if admissible:
        lo, hi = admissible
        h = h[(h >= lo) & (h <= hi)]
        notes.append(f"admissible {lo} <= h <= {hi} (inclusive)")
    px_area = abs(res[0] * res[1])
    stats = {"pixels": int(h.size), "support_area_m2": h.size * px_area,
             "mean": float(h.mean()) if h.size else None, "min": float(h.min()) if h.size else None,
             "max": float(h.max()) if h.size else None}
    for p in percentiles:
        stats[f"p{p}"] = float(np.percentile(h, p, method="linear")) if h.size else None
    if threshold is not None:
        k = int((h >= threshold).sum())
        stats.update({f"pixels_ge_{threshold}": k, f"area_ge_{threshold}_m2": k * px_area})
    return ToolResult(stats["mean"], "m", [Evidence(dsm_id, f"{src_file(dsm_id)}, band 1"),
                                           Evidence(dtm_id, f"{src_file(dtm_id)}, band 1")], notes, data=stats)


def grid_stats(source_id: str, geoms=None, geoms_crs=None) -> ToolResult:
    """Basic statistics of a continuous raster (NaN/nodata excluded), e.g. the King County teaching grids."""
    a, tf, crs, nd, res = _read(source_id, "float64")
    valid = np.isfinite(a) & ((a != nd) if nd is not None and np.isfinite(nd) else True)
    if geoms is not None:
        import geopandas as gpd
        valid &= _mask(gpd.GeoSeries(list(geoms), crs=geoms_crs or crs).to_crs(crs), tf, a.shape)
    v = a[valid]
    return ToolResult(int(v.size), "valid cells", [Evidence(source_id, f"{src_file(source_id)}, band 1")],
                      [f"cell size {res}", "NaN = no data"],
                      data={"min": float(v.min()) if v.size else None, "max": float(v.max()) if v.size else None,
                            "mean": float(v.mean()) if v.size else None, "nan_cells": int((~np.isfinite(a)).sum())})
