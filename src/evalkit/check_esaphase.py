"""Independent checks of `qaloop.esaphase` (evaluation only; never used to train or tune a model).

Rasters are read with rasterio, cells are selected with `geometry_mask` (centres inside, all_touched=False), and geodesic cell areas come from pyproj.Geod
per cell row; no code is shared with qaloop/citytools.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_esaphase
"""
from __future__ import annotations

import glob
import json
import re
import sys
import types

import numpy as np
import rasterio
from pyproj import Geod
from rasterio.features import geometry_mask
from shapely.geometry import box, shape

from citytools.core import find_source, src_path

P = "urban_greenery__esa-worldcover-sa-with-geoboundaries"
G = Geod(ellps="WGS84")


def _ras(pat):
    return rasterio.open(src_path(find_source(P, pat)))


def _bnd(name):
    gj = json.load(open(src_path(find_source(P, r"municipalities\.geojson"))))
    for f in gj["features"]:
        if name.lower() in json.dumps(f["properties"]).lower():
            return shape(f["geometry"])
    raise KeyError(name)


def _classes(ds, geom):
    a = ds.read(1)
    m = geometry_mask([geom], out_shape=a.shape, transform=ds.transform, invert=True) & (a != 0)
    h, w = a.shape
    rows = np.arange(h)
    lat0 = ds.transform.f + rows * ds.transform.e
    lat1 = lat0 + ds.transform.e
    x0, x1 = ds.transform.c, ds.transform.c + ds.transform.a
    ra = np.array([abs(G.polygon_area_perimeter([x0, x1, x1, x0], [la, la, lb, lb])[0]) for la, lb in zip(lat0, lat1)])
    out = {}
    for code in np.unique(a[m]):
        sel = m & (a == code)
        out[int(code)] = (int(sel.sum()), float((sel.sum(axis=1) * ra).sum() / 1e6))
    return out, a, m, ra


def _facts(question, context):
    from qaloop import esaphase
    from citytools.core import src_file
    q = types.SimpleNamespace(Question=question, Context=context)
    import pandas as pd
    qs = pd.read_parquet("data/catalog/questions.parquet")
    sids = list(qs[qs.pack_id == P].Source_IDs.iloc[0])
    return esaphase.block(q, types.SimpleNamespace(pack_id=P, source_ids=sids))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:600]}")
    return float(m.group(1).replace(",", ""))


def run():
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    ct = "Historical 2021 classification within the supplied City of Cape Town boundary representing 2020."
    ctc = "Compare supplied 2020 v100 and 2021 v200 windows within the same Cape Town boundary."
    et = "eThekwini: supplied 2020 boundary and 2021 S30E030 raster window."
    cb, eb = _bnd("Cape Town"), _bnd("eThekwini")
    d21, d20, det = _ras(r"cape_town_2021"), _ras(r"cape_town_2020"), _ras(r"ethekwini_north")
    c21, *_ = _classes(d21, cb)
    c20, a20, m20, ra = _classes(d20, cb)
    ce, *_ = _classes(det, eb)
    tot21 = sum(v[1] for v in c21.values())
    t = _facts("My first script counted the tree cells and multiplied by 100 m². It gives roughly 449 km². Can you check the area?", ct)
    check("CT tree area", _num(t, r"cell-area sum for the tree-cover class is ([\d,\.]+) km"), c21[10][1], 0.06)
    check("CT tree cells", _num(t, r"([\d,]+) tree cells x"), c21[10][0], 0)
    t = _facts("How much larger is the mapped Tree cover area in the 2021 edition than in the 2020 edition—both in km² and as a percentage of the older figure?", ctc)
    check("CT 2020 tree", _num(t, r"vs ([\d,\.]+) km² \(2020\)"), c20[10][1], 0.06)
    check("CT change pct", _num(t, r"\+([\d\.]+) % of the older"), (c21[10][1] - c20[10][1]) / c20[10][1] * 100)
    t = _facts("Could the built-up cells give us the length of the road network?", ct)
    check("CT built-up", _num(t, r"Cape Town 2021: ([\d,\.]+) km²"), c21[50][1], 0.06)
    a21 = d21.read(1)
    both = m20 & (a21 != 0)
    t = _facts("Across all classes, what share of the jointly valid Cape Town cells has a different label in the newer map?", ctc)
    check("CT differ", _num(t, r"ANSWER: ([\d\.]+) % of the jointly"), (a20 != a21)[both].sum() / both.sum() * 100)
    check("CT joint", _num(t, r"\(([\d,]+) cells\)"), int(both.sum()), 0)
    t = _facts("On the aligned maps, how many Cape Town cells move from Tree cover to Built-up, and what area is that?", ctc)
    sel = both & (a20 == 10) & (a21 == 50)
    check("tree->built cells", _num(t, r"ANSWER: ([\d,]+) Cape Town cells"), int(sel.sum()), 0)
    check("tree->built km2", _num(t, r"area of ([\d\.]+) km²"), float((sel.sum(axis=1) * ra).sum() / 1e6))
    t = _facts("I want to separate newly tree-labelled cells from cells that stopped being tree-labelled. What are those two counts?", ctc)
    gain, lose = both & (a20 != 10) & (a21 == 10), both & (a20 == 10) & (a21 != 10)
    check("gain cells", _num(t, r"newly tree-labelled cells ([\d,]+)"), int(gain.sum()), 0)
    check("lose cells", _num(t, r"stopped being tree-labelled ([\d,]+)"), int(lose.sum()), 0)
    t = _facts("Does our mapped part of eThekwini contain any Mangroves-class cells? Give the area to two decimal places.", et)
    check("mangrove km2", _num(t, r"\(class 95\): ([\d\.]+) km²"), ce[95][1])
    check("mangrove cells", _num(t, r"km² \(([\d,]+) cells\)"), ce[95][0], 0)
    t = _facts("For the same northern extract, what percentage is Built-up? Keep water in the total.", et)
    check("ET built-up pct", _num(t, r"Built-up is ([\d\.]+) %"), ce[50][1] / sum(v[1] for v in ce.values()) * 100)
    t = _facts("Before we publish a Durban-wide number, what percentage of the supplied eThekwini boundary is actually covered by this northern tile? Use vector area.", et)
    tile = box(*det.bounds)
    area = lambda g: abs(G.geometry_area_perimeter(g)[0]) / 1e6
    check("coverage pct", _num(t, r"covers ([\d\.]+) % of the supplied"), area(eb.intersection(tile)) / area(eb) * 100, 0.02)
    t = _facts("These files are already cropped and named Cape Town. Can I just count every cell in the rectangle for the municipal total?", ct)
    check("rect cells", _num(t, r"gives ([\d,]+) cells"), d21.width * d21.height, 0)
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
