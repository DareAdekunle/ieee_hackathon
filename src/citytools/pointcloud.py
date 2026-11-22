"""Point-cloud tools (LAZ, read on demand, chunked so 24M-point files fit in memory).

Conventions from the pack guides:
- Count actual point records. Polygon selections include boundaries and exclude hole interiors.
- Classification codes are codes, not object labels; flags (withheld, synthetic, key-point) are separate fields.
- King County teaching grids: exclude withheld or class 7/18; 10-US-survey-foot cells; columns
  floor((rawX - xmin*100)/1000), rows floor((ymax*100 - rawY)/1000), one-cell padding; units stay in source units.
"""
from __future__ import annotations

import laspy
import numpy as np
import pandas as pd
import shapely
from shapely import contains_xy, prepare

from .core import Evidence, ToolResult, src_file, src_path

CHUNK = 2_000_000


def header(source_id: str) -> dict:
    with laspy.open(src_path(source_id)) as f:
        h = f.header
        crs = h.parse_crs()
        return {"file": src_file(source_id), "points": h.point_count, "version": str(h.version),
                "point_format": h.point_format.id, "scales": h.scales.tolist(), "offsets": h.offsets.tolist(),
                "mins": h.mins.tolist(), "maxs": h.maxs.tolist(), "crs": crs.to_string() if crs else None,
                "dimensions": list(h.point_format.dimension_names)}


def _chunks(source_id, fields=("x", "y", "z", "classification", "withheld")):
    with laspy.open(src_path(source_id)) as f:
        for pts in f.chunk_iterator(CHUNK):
            out = {}
            for k in fields:
                if k == "withheld":
                    out[k] = np.asarray(pts.withheld, bool) if "withheld" in pts.point_format.dimension_names else \
                        np.asarray((pts.classification_flags & 4) > 0 if hasattr(pts, "classification_flags") else
                                   np.zeros(len(pts), bool))
                elif k in ("X", "Y", "Z"):
                    out[k] = np.asarray(getattr(pts, k), np.int64)
                else:
                    out[k] = np.asarray(getattr(pts, k))
            yield out


def _in_poly(poly, x, y):
    """Boundary-inclusive, holes excluded: covers = contains or on the boundary."""
    prepare(poly)
    inside = contains_xy(poly, x, y)
    edge = ~inside
    if edge.any():
        b = poly.boundary
        prepare(b)
        on = shapely.intersects_xy(b, x[edge], y[edge])
        inside[np.where(edge)[0][on]] = True
    return inside


def class_counts(source_id: str, polygon=None, exclude_withheld: bool = False) -> ToolResult:
    """Point counts per classification code (optionally inside a polygon in the cloud's own XY CRS)."""
    totals, zmin, zmax, n_with = {}, np.inf, -np.inf, 0
    for c in _chunks(source_id):
        m = np.ones(len(c["x"]), bool)
        if polygon is not None:
            m &= _in_poly(polygon, c["x"], c["y"])
        n_with += int((c["withheld"] & m).sum())
        if exclude_withheld:
            m &= ~c["withheld"]
        cls, cnt = np.unique(c["classification"][m], return_counts=True)
        for k, v in zip(cls, cnt):
            totals[int(k)] = totals.get(int(k), 0) + int(v)
        if m.any():
            zmin, zmax = min(zmin, c["z"][m].min()), max(zmax, c["z"][m].max())
    df = pd.DataFrame(sorted(totals.items()), columns=["classification", "points"])
    notes = ["point records counted (not unique locations)", f"withheld flag set on {n_with} selected points"]
    if polygon is not None:
        notes.append("polygon boundary included, holes excluded")
    return ToolResult(int(df.points.sum()), "points", [Evidence(source_id, f"{src_file(source_id)}, point records")],
                      notes, data={"by_class": df, "z_min": float(zmin), "z_max": float(zmax)})


def z_stats(source_id: str, polygon=None, classes: tuple | None = None, percentiles=(50, 95)) -> ToolResult:
    """Z statistics of selected points (source units). Loads selected Z values only."""
    zs = []
    for c in _chunks(source_id):
        m = np.ones(len(c["x"]), bool)
        if polygon is not None:
            m &= _in_poly(polygon, c["x"], c["y"])
        if classes is not None:
            m &= np.isin(c["classification"], classes)
        zs.append(c["z"][m])
    z = np.concatenate(zs) if zs else np.array([])
    stats = {"points": int(z.size), "min": float(z.min()) if z.size else None, "max": float(z.max()) if z.size else None,
             "mean": float(z.mean()) if z.size else None}
    for p in percentiles:
        stats[f"p{p}"] = float(np.percentile(z, p, method="linear")) if z.size else None
    return ToolResult(stats["points"], "points", [Evidence(source_id, f"{src_file(source_id)}, point Z values")],
                      ["Z in source vertical units"], data=stats)


def teaching_grids(source_id: str, cell_raw: int = 1000, xmin: float | None = None, ymax: float | None = None) -> ToolResult:
    """Rebuild the King County min (class 2) / max (all eligible) grids exactly as the reading guide defines them.

    Uses raw integer coordinates; cell_raw=1000 raw units = 10 US survey feet at scale 0.01.
    The 'recorded extent' is the tile extent: floor(header min X) and ceil(header max Y) by default
    (header max Y 224999.99 -> 225000). Verified cell-for-cell against the supplied grids.
    Returns arrays (min_grid, max_grid) with NaN for empty cells and one-cell padding.
    """
    h = header(source_id)
    xmin = float(np.floor(h["mins"][0])) if xmin is None else xmin
    ymax = float(np.ceil(h["maxs"][1])) if ymax is None else ymax
    xmax, ymin = float(np.ceil(h["maxs"][0])), float(np.floor(h["mins"][1]))     # tile extent
    ncols = int(np.ceil((round(xmax * 100) - round(xmin * 100)) / cell_raw)) + 2   # + one padding cell each side
    nrows = int(np.ceil((round(ymax * 100) - round(ymin * 100)) / cell_raw)) + 2
    gmin = np.full((nrows, ncols), np.nan)
    gmax = np.full((nrows, ncols), np.nan)
    for c in _chunks(source_id, fields=("X", "Y", "z", "classification", "withheld")):
        ok = ~c["withheld"] & ~np.isin(c["classification"], (7, 18))
        col = np.floor((c["X"] - round(xmin * 100)) / cell_raw).astype(int) + 1
        row = np.floor((round(ymax * 100) - c["Y"]) / cell_raw).astype(int) + 1
        z = c["z"]
        for grid, sel, fn in ((gmax, ok, np.fmax), (gmin, ok & (c["classification"] == 2), np.fmin)):
            idx = row[sel] * ncols + col[sel]
            vals = z[sel]
            flat = grid.ravel()
            order = np.argsort(idx)
            idx_s, vals_s = idx[order], vals[order]
            uniq, start = np.unique(idx_s, return_index=True)
            red = (np.maximum if fn is np.fmax else np.minimum).reduceat(vals_s, start)
            flat[uniq] = fn(flat[uniq], red)
    return ToolResult((nrows, ncols), "cells", [Evidence(source_id, f"{src_file(source_id)}, point records")],
                      ["withheld and class 7/18 excluded", "min grid: class 2 only", "one-cell padding", "source units"],
                      data={"min_grid": gmin, "max_grid": gmax})
