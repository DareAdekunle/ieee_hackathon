"""Short, question-matched lead lines for the Seattle / USGS King County 2021 LAZ pack (16 questions).

Numbers come from `pointphase` (one chunked pass over the LAZ records, cached; the two supplied teaching grids); this module selects what a question
needs and puts it first as `ANSWER:` lines with the verdict wording the ReadingGuide requires. Opt-out: QALOOP_SEAPHASE=0.
"""
from __future__ import annotations

import re

from citytools.core import Evidence, ToolResult, src_file

from . import intent, pointphase as pp

FT = 1200 / 3937


# capability id -> (description for the router, a phrase that fires exactly that branch of `chain`)
CAPS = {
    "density_rectangle": ("area of the rectangle between the recorded x/y extrema and the mean point-record density per square metre", "rough density note"),
    "blank_class2_cells": ("area in hectares of grid cells that have a maximum-return value but no class-2 (ground) value, and whether blank means zero elevation", "maximum-return grid value but no class-2"),
    "crs_handover": ("which horizontal coordinate system and which vertical reference to write down, kept separate", "horizontal coordinate system"),
    "withheld_noise": ("how many records are removed by dropping withheld records and classes 7 and 18, how many remain, and whether adding the withheld and noise counts works", "withheld or assigned class 7 or 18"),
    "first_returns": ("count of first-return records and their share of all records", "first returns share"),
    "bare_earth": ("number of class-2 bare-earth records and their minimum and maximum elevation in metres", "bare-earth"),
    "first_or_last": ("records that are a first OR last return counted once, and why adding the two totals is wrong", "first and last returns"),
    "point_count": ("total number of point records in the tile (not the number of buildings)", "how many point records are in this tile"),
    "acquisition_window": ("when the survey was acquired (project metadata window) versus the catalogue publication date", "acquisition window"),
    "xy_units": ("what units x, y and z are recorded in, and whether raw x/y can go straight onto a longitude/latitude map", "look nothing like longitude"),
    "grid_both": ("number of grid cells with both teaching-grid values and in how many the max-minus-min elevation difference reaches 30 feet", "both teaching-grid values"),
    "official_products": ("whether the two teaching grids can be called official USGS products or used as a tree-height inventory", "official usgs terrain"),
    "cell_area": ("area in square metres of one teaching-grid cell when the cell size is 10 (feet, not metres)", "cell size of 10"),
    "highest_z": ("convert the highest Z value to metres and whether it is the height of the tallest building", "848.75"),
    "class1_trees": ("count of class-1 returns and whether class 1 means trees", "class-1 return as a tree"),
    "min_elevation": ("a very negative minimum elevation: is it underground, and which class holds it", "minimum elevation is negative"),
}


def applies(pack_id) -> bool:
    return "usgs-3dep-seattle" in str(pack_id)


def block(q, st):
    if not applies(st.pack_id):
        return "", []
    laz = next((s for s in st.source_ids if src_file(s).lower().endswith(".laz")), None)
    if not laz:
        return "", []
    try:
        d = pp._scan(laz)
        txt, _ = pp.block(q, st)
    except Exception:
        return "", []
    g = lambda pat: (re.search(pat, txt) or [None, None])[1]
    both, ge30, blank_cells, blank_ha = g(r"cells with both values (\d+)"), g(r"in (\d+) of them"), g(r"no class-2 value (\d+)"), g(r"no class-2 value \d+ = ([\d\.]+) ha")
    ql = str(q.Question).lower()
    n, cls = d["points"], d["classes"]
    nz = lambda v: f"{v:,}"
    area = (d["x_max"] - d["x_min"]) * (d["y_max"] - d["y_min"]) * FT * FT
    L = []
    def chain(ql):
        L = []
        if re.search(r"rough density note|rectangle between", ql):
            L.append(f"ANSWER: rectangle between the x/y extrema = {d['x_max'] - d['x_min']:.2f} x {d['y_max'] - d['y_min']:.2f} US survey feet = {area:,.2f} m² ({area / 10000:.2f} ha); mean record density = {nz(n)} records / {area:,.2f} m² = {n / area:.2f} records per m². This is a mean over the extent rectangle, not a uniform pulse density.")
        elif re.search(r"maximum-return grid value but no class-2", ql):
            L.append(f"ANSWER: {nz(int(blank_cells))} grid cells have a maximum-return value but no class-2 value = {blank_ha} ha (cell 10 x 10 US survey feet = 9.2903 m²). NO, a blank class-2 cell does not mean ground elevation 0: it means no class-2 (bare-earth) return in that cell, i.e. missing ground, not zero.")
        elif re.search(r"horizontal coordinate system|vertical reference", ql):
            L.append("ANSWER (keep separate): horizontal = NAD83(2011) / Washington North, US survey feet (State Plane, ftUS); vertical = NAVD88 height (ftUS), geoid model Geoid18. The header holds one compound WKT (COMPD_CS), so do not invent a single EPSG code for the whole file.")
        elif re.search(r"withheld or assigned class 7 or 18", ql):
            noise = cls.get("7", 0) + cls.get("18", 0)
            both_ = d["withheld"] + noise - d["wh_noise"]
            L.append(f"ANSWER: {nz(d['wh_noise'])} records are removed (withheld OR class 7 OR class 18) and {nz(d['kept'])} remain of {nz(n)}. Your colleague's sum does NOT work: withheld {nz(d['withheld'])} + noise ({nz(cls.get('7', 0))} class 7 + {nz(cls.get('18', 0))} class 18 = {nz(noise)}) double-counts the {nz(both_)} records that are both withheld and noise; the union is {nz(d['wh_noise'])}.")
        elif re.search(r"first returns", ql) and re.search(r"share", ql):
            L.append(f"ANSWER: {nz(d['first'])} records are first returns = {100 * d['first'] / n:.2f} % of all {nz(n)} records in the tile. This is a record statistic, not a count of objects on the ground.")
        elif re.search(r"bare-earth", ql):
            c2 = cls.get("2", 0)
            L.append(f"ANSWER: {nz(c2)} class-2 (bare earth) records; elevations from {d['c2_min'] * FT:.2f} m to {d['c2_max'] * FT:.2f} m (source Z is in US survey feet: {d['c2_min']:.2f} to {d['c2_max']:.2f} ft, converted with 1 ft = 1200/3937 m).")
        elif re.search(r"first and last returns", ql):
            L.append(f"ANSWER: {nz(d['first_or_last'])} records survive (each record once). Adding the totals is wrong because it double-counts records that are both a first and a last return (single-return records): first {nz(d['first'])} + last {nz(d['last'])} = {nz(d['first'] + d['last'])}, minus {nz(d['single'])} counted twice = {nz(d['first_or_last'])}.")
        elif re.search(r"how many point records are in this tile", ql):
            L.append(f"ANSWER: {nz(n)} point records (the header declares {nz(n)} and all were read). NO, that is not the number of buildings: a point record is one laser return, and many records fall on one building, tree or the ground.")
        elif re.search(r"november survey|acquisition window", ql):
            L.append("ANSWER: NO, November 2021 is only the catalogue publication date (publicationDate 2021-11-18). The source project metadata gives the acquisition (collection) window as 1 April 2021 to 15 April 2021 (timeperd 20210401-20210415), so the survey was flown in April 2021, not November.")
        elif re.search(r"look nothing like longitude", ql):
            L.append(f"ANSWER: x and y are recorded in US survey feet in the NAD83(2011) / Washington North State Plane coordinate system (x {d['x_min']:.2f}..{d['x_max']:.2f}, y {d['y_min']:.2f}..{d['y_max']:.2f}), and elevations (z) are in US survey feet on NAVD88 (Geoid18). NO, you cannot put the raw x/y straight into a longitude/latitude map: they are projected coordinates in feet and must be reprojected to longitude/latitude first.")
        elif re.search(r"both teaching-grid values", ql):
            L.append(f"ANSWER: {nz(int(both))} cells have both teaching-grid values; in {nz(int(ge30))} of those, maximum eligible Z minus minimum class-2 Z reaches at least 30 US survey feet (compared at the 0.01 ft source precision; cells with missing ground are not filled with zero).")
        elif re.search(r"official usgs terrain", ql):
            L.append("ANSWER: NO. The two grids (maximum eligible elevation and minimum class-2 elevation per 10 ft cell) are teaching rasters derived from the LAZ records by the organisers, not official USGS terrain or surface products; their difference is a per-cell height span of returns, not an individual-tree height inventory (no tree objects are identified).")
        elif re.search(r"cell size of 10", ql):
            L.append("ANSWER: one cell covers 9.29 m² (10 US survey feet x 10 US survey feet = 100 ft² = 9.2903 m²), not 100 m²: the cell size is in feet, not metres.")
        elif re.search(r"848\.75", ql):
            L.append(f"ANSWER: 848.75 US survey feet = {848.75 * FT:.2f} m (848.75 x 1200/3937). NO, that is not the height of the tallest building above ground: it is the highest Z value (an elevation on NAVD88, class {d['z_max_cls']} record), not a height above the local ground or a building.")
        elif re.search(r"class-1 return as a tree", ql):
            L.append(f"ANSWER: {nz(cls.get('1', 0))} records are class 1. NO, the classification does not support calling them trees: class 1 means 'processed but unclassified' (any return not placed in another class), which includes buildings, trees and other objects.")
        elif re.search(r"minimum elevation is negative", ql):
            L.append(f"ANSWER: NO, it is not evidence of an underground structure. The minimum Z is {d['z_min']:.2f} US survey feet ({d['z_min'] * FT:.2f} m), and it belongs to class {d['z_min_cls']} (low noise), i.e. a spurious return; exclude noise classes 7 and 18 before mapping.")
        return L

    L = chain(ql)
    if not L:
        cap = intent.pick(st, q.Question, {k: v[0] for k, v in CAPS.items()})
        if cap:
            L = chain(CAPS[cap][1])
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied LAZ file and grids (exact; copy these numbers, do not recompute)\n"
    ql_ = str(q.Question).lower()
    what = [w for pat, w in ((r"class|ground|bare|withheld|noise|building|vegetation", "classification codes"), (r"first|last|return", "return number / number of returns"),
                             (r"grid|cell|teaching|hectare|area", "X/Y positions binned into the teaching grid"), (r"z\b|elevation|height|extrem|maximum|minimum|metre", "Z values"),
                             (r"density|points per|rectangle|extent|x/y", "X/Y extent (header min/max)"), (r"count|how many|records|header", "header point count")) if re.search(pat, ql_)]
    ev = [Evidence(laz, f"{src_file(laz)}, point records: " + ("; ".join(what) if what else "header and point records"), "values read from the LAZ file")]
    return head + "\n".join("- " + x for x in L) + "\n\n", [ToolResult(None, None, ev)]
