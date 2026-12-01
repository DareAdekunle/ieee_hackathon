"""Independent checks of the numbers `qaloop.vecphase` puts in the prompt (evaluation only; never used to train or tune a model).

Each check recomputes a fact with a different method than vecphase (geopandas `to_crs`, shapely buffers, plain pandas) and
compares it with what vecphase prints. Run from the repo root:

    CITYTOOLS_PROJECT=. python -m evalkit.check_vecphase      (with `src` on sys.path)

Returns a list of (name, ok, detail); the module exits non-zero when any check fails.
"""
from __future__ import annotations

import re
import sys
import types

import geopandas as gpd
import numpy as np
import pandas as pd

from citytools.core import find_source, src_path

BERLIN = "urban_greenery__de-berlin-municipal-urban-trees-connected"
ZURICH = "urban_greenery__ch-zurich-urban-trees-connected"
RNB = "buildings_energy__fr-rnb-ign-building-reference-connected"


def _facts(pack: str, question: str, context: str = "") -> str:
    from qaloop import vecphase
    q = types.SimpleNamespace(Question=question, Context=context, pack_id=pack)
    block, _ = vecphase.block(q, types.SimpleNamespace(pack_id=pack))
    return block


def _num(txt: str, pat: str) -> float:
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in facts block:\n{txt[:600]}")
    return float(m.group(1).replace(",", ""))


def run() -> list[tuple[str, bool, str]]:
    out = []

    def check(name, got, want, tol=0.006):
        ok = abs(got - want) <= tol
        out.append((name, ok, f"vecphase {got} vs independent {want}"))

    # Berlin: lens overlap by high-resolution buffers, radius count by plain distances, box by plain comparisons
    a = gpd.read_file(src_path(find_source(BERLIN, r"anlagenbaeume\.geojson")))
    s = gpd.read_file(src_path(find_source(BERLIN, r"strassenbaeume\.geojson")))
    r1 = a[a.gisid == "00008100_0029b9f2"].iloc[0]; r2 = a[a.gisid == "00008100_0029b9f6"].iloc[0]
    c1 = r1.geometry.buffer(r1.kronedurch / 2, quad_segs=2000); c2 = r2.geometry.buffer(r2.kronedurch / 2, quad_segs=2000)
    t = _facts(BERLIN, "For park trees 00008100_0029b9f2 and 00008100_0029b9f6, use circular crowns centred on the native points with the recorded diameters. "
                       "How much ground is covered by at least one circle? Please avoid double-counting the shared area.")
    check("berlin overlap area", _num(t, r"shared area ([\d,\.]+) m2"), c1.intersection(c2).area, 0.01)
    check("berlin union area", _num(t, r"union, no double counting\) ([\d,\.]+) m2"), c1.union(c2).area, 0.01)
    anchor = a[a.gisid == "00008100_0014f10e"].geometry.iloc[0]
    t = _facts(BERLIN, "For a hypothetical site visit centred on park tree 00008100_0014f10e, how many returned tree points lie within 20 metres, including the centre tree? Use both layers.")
    check("berlin 20 m count", _num(t, r"boundary included\): ([\d,]+)"), int((a.distance(anchor) <= 20 + 1e-9).sum() + (s.distance(anchor) <= 20 + 1e-9).sum()), 0)
    allr = pd.concat([a, s])
    ins = (allr.geometry.x.between(391000, 392000)) & (allr.geometry.y.between(5819500, 5820500))
    t = _facts(BERLIN, "Check the returned points against the inclusive box 391000 ≤ easting ≤ 392000 and 5819500 ≤ northing ≤ 5820500. Which gisid is outside?")
    check("berlin box remain", _num(t, r"([\d,]+) records remain"), int(ins.sum()), 0)
    tilia = int((allr.gattung == "Tilia").sum())
    t = _facts(BERLIN, "Is Tilia equally common in the park and street layers? Give its percentage within each layer.")
    check("berlin pooled Tilia", _num(t, r"pooled ([\d,]+) of"), tilia, 0)

    # Zurich: radius count via geopandas to_crs
    r = gpd.read_file(src_path(find_source(ZURICH, r"register\.geojson"))).to_crs(2056)
    anc = r[r.baumnummer == "WD-10651"].geometry.iloc[0]
    t = _facts(ZURICH, "Suppose we review every register location within 75 m of WD-10651, including the anchor. How many records are in that circle?")
    check("zurich 75 m count", _num(t, r"boundary included\): ([\d,]+)"), int((r.distance(anc) <= 75 + 1e-9).sum()), 0)
    inv = gpd.read_file(src_path(find_source(ZURICH, r"inventory\.geojson")))
    bk = inv.baumnummer.astype(str)
    stripped = set(bk[bk.str.startswith("BK_")].str[3:]); regk = set(r.baumnummer.astype(str))
    t = _facts(ZURICH, "For a string audit, remove exactly the leading BK_ from inventory IDs and compare those keys with register baumnummer values. How many keys occur only in the register?")
    check("zurich keys in both", _num(t, r"in both ([\d,]+)"), len(stripped & regk), 0)

    # RNB: footprint areas via geopandas to_crs(2154)
    g = gpd.read_file(src_path(find_source(RNB, r"Buildings\.geojson"))).set_crs(4326, allow_override=True).to_crs(2154)
    area = g.geometry.area
    t = _facts(RNB, "Add up the footprint areas we can actually measure from this extract. What is the total in hectares, keeping any holes excluded?")
    check("rnb total m2", _num(t, r"total ([\d,\.]+) m2"), float(area[~g.geometry.geom_type.eq("Point")].sum()), 0.01)
    check("rnb largest m2", _num(t, r"largest \w+ = ([\d,\.]+) m2"), float(area.max()), 0.01)
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
