"""Independent checks of `qaloop.seaphase` (evaluation only; never used to train or tune a model).

The LAZ file is read in one go with laspy and every figure is recomputed with plain numpy; the teaching grids with rasterio.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_seaphase
"""
from __future__ import annotations

import re
import sys
import types

import laspy
import numpy as np
import pandas as pd
import rasterio

from citytools.core import find_source, src_path

P = "urban_greenery__usgs-3dep-seattle-king2021"
FT = 1200 / 3937


def _facts(question):
    from qaloop import seaphase
    qs = pd.read_parquet("data/catalog/questions.parquet")
    row = qs[qs.pack_id == P].iloc[0]
    q = types.SimpleNamespace(Question=question, Context=row.Context)
    return seaphase.block(q, types.SimpleNamespace(pack_id=P, source_ids=list(row.Source_IDs)))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:600]}")
    return float(m.group(1).replace(",", ""))


def run():
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    las = laspy.read(src_path(find_source(P, r"Survey\.laz")))
    n = len(las.points)
    c, z = np.asarray(las.classification), np.asarray(las.z)
    x, y = np.asarray(las.x), np.asarray(las.y)
    rn, nr = np.asarray(las.return_number), np.asarray(las.number_of_returns)
    wh = np.asarray(las.withheld).astype(bool)
    t = _facts("How many point records are in this tile? A draft has used that as the number of buildings.")
    check("points", _num(t, r"ANSWER: ([\d,]+) point records"), n, 0)
    t = _facts("Could you count just the records marked as first returns, and give their share of all records in this tile?")
    check("first", _num(t, r"ANSWER: ([\d,]+) records are first"), int((rn == 1).sum()), 0)
    check("first pct", _num(t, r"= ([\d\.]+) % of all"), (rn == 1).mean() * 100)
    t = _facts("I want to keep first and last returns, but each source record only once. How many records survive?")
    check("first or last", _num(t, r"ANSWER: ([\d,]+) records survive"), int(((rn == 1) | (rn == nr)).sum()), 0)
    t = _facts("For a hypothetical screening rule, drop anything marked withheld or assigned class 7 or 18. How many records are removed and how many remain?")
    rem = wh | np.isin(c, (7, 18))
    check("removed", _num(t, r"ANSWER: ([\d,]+) records are removed"), int(rem.sum()), 0)
    check("remain", _num(t, r"and ([\d,]+) remain"), int((~rem).sum()), 0)
    t = _facts("For bare-earth returns only, how many class-2 records are there, and what are their minimum and maximum elevations in metres?")
    check("class2", _num(t, r"ANSWER: ([\d,]+) class-2"), int((c == 2).sum()), 0)
    check("class2 min m", _num(t, r"elevations from ([\d\.]+) m"), float(z[c == 2].min() * FT))
    check("class2 max m", _num(t, r"to ([\d\.]+) m \("), float(z[c == 2].max() * FT))
    t = _facts("Someone labelled every class-1 return as a tree. How many records does that involve?")
    check("class1", _num(t, r"ANSWER: ([\d,]+) records are class 1"), int((c == 1).sum()), 0)
    t = _facts("For a rough density note, divide all point records by the rectangle between the file's recorded x/y extrema.")
    area = (x.max() - x.min()) * (y.max() - y.min()) * FT * FT
    check("rect m2", _num(t, r"= ([\d,\.]+) m² \("), area, 0.5)
    check("density", _num(t, r"= ([\d\.]+) records per m"), n / area)
    t = _facts("The highest Z in the file is 848.75. What is that in metres?")
    check("848.75 m", _num(t, r"= ([\d\.]+) m \("), 848.75 * FT)
    t = _facts("The minimum elevation is negative and very large in magnitude. Is that evidence of an underground structure?")
    check("min z class", _num(t, r"belongs to class (\d+)"), int(c[z.argmin()]), 0)
    # grids
    mx = rasterio.open(src_path(find_source(P, r"eligible_max"))).read(1).astype("float64")
    mn = rasterio.open(src_path(find_source(P, r"class2_min"))).read(1).astype("float64")
    nd = lambda p: rasterio.open(src_path(find_source(P, p))).nodata
    mx[mx == nd(r"eligible_max")] = np.nan
    mn[mn == nd(r"class2_min")] = np.nan
    t = _facts("For a screening-only map, how many cells have both teaching-grid values, and in how many of those does maximum eligible Z minus minimum class-2 Z reach at least 30 US survey feet?")
    both = ~np.isnan(mx) & ~np.isnan(mn)
    check("both cells", _num(t, r"ANSWER: ([\d,]+) cells have both"), int(both.sum()), 0)
    check(">=30 ft", _num(t, r"in ([\d,]+) of those"), int((np.round(mx[both] - mn[both], 2) >= 30).sum()), 0)
    t = _facts("How much area, in hectares, has a maximum-return grid value but no class-2 grid value?")
    sel = ~np.isnan(mx) & np.isnan(mn)
    check("blank class2 cells", _num(t, r"ANSWER: ([\d,]+) grid cells"), int(sel.sum()), 0)
    check("blank class2 ha", _num(t, r"= ([\d\.]+) ha"), sel.sum() * 100 * FT * FT / 10000)
    return out


if __name__ == "__main__":
    res = run()
    for nme, ok, d in res:
        print(("PASS " if ok else "FAIL ") + nme + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
