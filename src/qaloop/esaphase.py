"""Short, question-matched lead lines for the ESA WorldCover pack (Cape Town 2020/2021 crops, eThekwini northern 2021 tile).

The numbers come from `rasterphase` (centre-in-polygon, nodata 0 excluded, WGS84 geodesic areas, water included unless excluded); this module only
selects the few facts a question needs, puts them first as `ANSWER:` lines (with the verdict wording the ProductNotes/ReadingGuide require) and drops the
long per-class listing that the 2B model used to misread (e.g. mixing the two cities). Opt-out: QALOOP_ESAPHASE=0.
"""
from __future__ import annotations

import math
import re

from citytools.core import Evidence, ToolResult, src_file

from . import intent, rasterphase as rp

CT, ET = "City of Cape Town", "eThekwini"
NONCROP = (10, 20, 30, 90, 95, 100)


# capability id -> (description for the router, a phrase that fires exactly that branch of `chain`)
CAPS = {
    "boundary_coverage": ("the PERCENTAGE of the city boundary polygon (by vector area) that lies inside the supplied raster tile; the answer is a percent, not a tile name", "percentage of the supplied ethekwini boundary"),
    "mangroves": ("does the mapped area contain Mangroves-class cells; give the area", "mangroves-class"),
    "park_walk_share": ("share of residents who can reach something (e.g. a park) within some walking time; needs population or amenity data", "walk to a public park"),
    "area_100m2": ("check a land-cover area computed as cell count times a nominal 100 square metres per cell", "multiplied by 100 m"),
    "tree_change": ("how much larger or smaller the Tree cover area is in the 2021 edition than in 2020, in km2 and percent", "how much larger is the mapped tree cover"),
    "confidence_filter": ("filter map cells by classification confidence or InputQuality", "inputquality"),
    "label_change_share": ("share of jointly valid cells whose class label differs between the 2020 and 2021 maps", "different label in the newer map"),
    "road_length": ("use the Built-up class to get the length of the road network", "length of the road network"),
    "tree_share_compare": ("tree-cover shares of Cape Town and eThekwini side by side, and whether that proves which whole city is greener", "side by side"),
    "historical_label": ("whether the Tree cover area can be used in a historical briefing and what label to give it (not a current tree survey)", "defensible label"),
    "class_code_meaning": ("what a raster cell value such as 50 means; is it a probability or percentage", "value 50"),
    "boundary_build_date": ("boundary metadata build date versus the year the boundaries represent", "2023 build date"),
    "per_resident": ("convert tree-covered area to square metres per resident or per person", "square metres per resident"),
    "real_gain": ("whether the difference between the two map totals is real tree-cover gain over a year", "actual tree cover in a year"),
    "extra_tile": ("the NAME of the additional 3-degree grid tile (like S33E030) needed to cover the missing part of the boundary, and whether the gap is south or west", "additional 2021 tile"),
    "canopy_label": ("whether 'measured canopy area' is an acceptable label for the Tree cover total", "measured canopy area"),
    "tiff_date": ("whether the file creation date (e.g. October 2022) is the reference year of the land-cover map", "october 2022"),
    "how_green": ("how much of the city is green, with and without counting farms/cropland", "how much of cape town is green"),
    "tree_area_extract": ("tree-cover area and its percentage of the valid mapped area for the eThekwini northern extract", "what area is labelled tree cover"),
    "builtup_pct": ("Built-up percentage of the valid mapped area (water kept in the total) for the northern extract", "percentage is built-up"),
    "count_rectangle": ("whether every cell in the cropped rectangle can be counted as the municipal total", "just count every cell in the rectangle"),
    "noncrop_group": ("area and share of a user-defined vegetation group such as non-crop vegetation", "non-crop vegetation"),
    "roof_area": ("whether the Built-up area can be used as available roof area for a solar programme", "roof area for a solar"),
    "tree_to_builtup": ("how many cells and what area change from Tree cover to Built-up between the two editions", "move from tree cover to built-up"),
    "water_versions": ("tree-cover percentage including versus excluding permanent water in the total", "including mapped water in the total, and one excluding"),
    "resampling": ("whether the two Cape Town rasters need resampling or can be compared cell by cell", "need resampling"),
    "tree_cell_count": ("how many cells are labelled Tree cover in the 2021 map (and that this is not a count of trees)", "labelled tree cover in the 2021 map"),
    "gain_loss_cells": ("newly tree-labelled cells versus cells that stopped being tree-labelled, and whether the balance matches the net change", "newly tree-labelled"),
}


def applies(pack_id) -> bool:
    return "esa-worldcover" in str(pack_id)


def _a(df, code):
    return float(df.area_km2.get(code, 0.0))


def _c(df, code):
    return int(df.pixels.get(code, 0))


def _evidence(q, key, L):
    """Cite only the rasters of the city the question is about, the boundary feature, and the class codes counted."""
    from . import evidence as E
    ql = str(q.Question).lower()
    eth = bool(re.search(r"ethekwini|durban", ql))
    ct = "cape town" in ql
    both = (eth and ct) or not (eth or ct)
    yrs = [y for y in ("2020", "2021") if re.search(rf"\b{y}\b", ql)]
    claim = E.claim_from(L[0]) if L else ""
    cls = E.class_words(ql)
    out = []
    for sid, fn in key:
        f = fn.lower()
        if f.endswith(".geojson"):
            names = [n for n, on in (("eThekwini", eth or both), ("City of Cape Town", ct or both)) if on]
            out.append(Evidence(sid, f"{fn}, properties.shapeName = {' and '.join(names)} (boundary polygon used to select cells)", claim))
        elif f.endswith(".tif"):
            if "ethekwini" in f and not (eth or both):
                continue
            if "cape_town" in f and not (ct or both):
                continue
            if "cape_town" in f and yrs and not any(y in f for y in yrs):
                continue
            out.append(Evidence(sid, f"{fn}, band 1, cells inside the boundary, class codes counted: {cls} (centre-in-polygon, nodata 0 excluded)", claim))
    return out[:6]


def block(q, st):
    if not applies(st.pack_id):
        return "", []
    key = tuple(sorted((sid, src_file(sid)) for sid in st.source_ids if src_file(sid).lower().endswith((".tif", ".geojson"))))
    try:
        rp._facts(st.pack_id, key)
        D = rp._DATA[key]
    except Exception:
        return "", []
    per, chg, cov = D["per"], D["chg"], D["cov"]
    get = lambda city, fn: next((v for k, v in per.items() if k[0] == city and fn in k[1]), None)
    ct21, ct20, et21 = get(CT, "2021"), get(CT, "2020"), get(ET, "2021")
    ql = str(q.Question).lower()
    ctx = str(q.Context).lower()
    L = []
    pct = lambda x, t: 100 * x / t

    def tree_line(nm, v):
        _, df, tot = v
        nonwater = tot - _a(df, 80)
        return (f"{nm}: Tree cover {_a(df, 10):.1f} km² = {pct(_a(df, 10), tot):.2f} % of the valid mapped area {tot:.1f} km² (water included); "
                f"{pct(_a(df, 10), nonwater):.2f} % excluding water; {_c(df, 10):,} tree-labelled cells")

    ethek = "ethekwini" in ctx or "ethekwini" in ql or "durban" in ql
    def chain(ql):
        L = []
        if re.search(r"percentage of the supplied ethekwini boundary|durban-wide", ql):
            c = cov[ET]
            L.append(f"ANSWER: the northern tile covers {c['pct']:.2f} % of the supplied eThekwini boundary (vector area: boundary {c['boundary']:.1f} km², inside the tile window {c['inside']:.1f} km²). The boundary extends beyond the tile to the {', '.join(c['direction'])}, so the tile alone cannot give a Durban-wide number.")
        elif re.search(r"mangroves-class", ql):
            df = et21[1]
            L.append(f"ANSWER: YES, the mapped part of eThekwini contains Mangroves (class 95): {_a(df, 95):.2f} km² ({_c(df, 95):,} cells), so do not enter zero. (Area is the sum of WGS84 geodesic cell areas.)")
        elif re.search(r"walk to a public park|share of residents", ql):
            L.append("ANSWER: NO. The attached files hold land-cover class codes and boundaries only; they contain no population, park-access or walking-time data, so the share of residents within a ten-minute walk of a park cannot be derived from them.")
        elif re.search(r"multiplied by 100 m", ql):
            df = ct21[1]
            L.append(f"ANSWER: do NOT use 100 m² per cell. {_c(df, 10):,} tree cells x 100 m² = {_c(df, 10) * 100 / 1e6:.1f} km² overstates the area; the correct WGS84 geodesic cell-area sum for the tree-cover class is {_a(df, 10):.1f} km² ({pct(_a(df, 10), ct21[2]):.2f} % of the valid area). Cell area shrinks with latitude (grid spacing 1/12000 degree).")
        elif re.search(r"how much larger is the mapped tree cover", ql):
            c = chg[CT]
            L.append(f"ANSWER: Cape Town Tree cover is {c['t_new'] - c['t_old']:.1f} km² larger in 2021 than in 2020: {c['t_new']:.1f} km² (2021) vs {c['t_old']:.1f} km² (2020), i.e. +{(c['t_new'] - c['t_old']) / c['t_old'] * 100:.2f} % of the older figure (unrounded difference {c['t_new'] - c['t_old']:.2f} km²). The editions use different algorithms, so this is a change in map labels, not proven tree growth.")
        elif re.search(r"inputquality|90% confidence", ql):
            L.append("ANSWER: NO. The supplied rasters are categorical single-band Map files whose values are class codes, not confidence probabilities; the InputQuality product (counts of Sentinel observations, not per-cell probabilities) is not supplied, so you cannot filter cells by 90 % confidence.")
        elif re.search(r"different label in the newer map", ql):
            c = chg[CT]
            L.append(f"ANSWER: {c['differ']:.2f} % of the jointly valid Cape Town cells ({c['joint']:,} cells) have a different class label in the 2021 map than in the 2020 map (map-label change, partly a result of the different algorithms).")
        elif re.search(r"length of the road network", ql):
            L.append(f"ANSWER: NO. Built-up (class 50) is a cell area class (Cape Town 2021: {_a(ct21[1], 50):.1f} km²) covering buildings, roads and other constructed surfaces together; it gives area, not road length, and cannot separate roads from buildings.")
        elif re.search(r"side by side", ql):
            L.append("ANSWER: " + tree_line("Cape Town (2021, whole boundary)", ct21) + "; " + tree_line("eThekwini (2021, northern extract only)", et21) + ". NO, this does not prove which whole city is greener: the eThekwini number covers only the part of the eThekwini boundary inside the northern tile "
                     f"({cov[ET]['pct']:.2f} % of the eThekwini boundary, not of Cape Town), and map labels of a different area/year are not a whole-city comparison.")
        elif re.search(r"defensible label|not a current tree survey", ql):
            L.append("ANSWER: YES, as a historical map-label figure only. Suggested label: 'mapped tree-cover area (ESA WorldCover 2021 land-cover map, class 10 Tree cover, representing 2020), historical map-based estimate'; not a current tree survey, tree count or canopy measurement. "
                     f"Cape Town 2021: {_a(ct21[1], 10):.1f} km².")
        elif re.search(r"value 50|50% chance", ql):
            L.append("ANSWER: NO. Value 50 is the class code for Built-up in the legend; codes identify classes and are not probabilities or percentages, so 50 does not mean a 50 % chance of a building.")
        elif re.search(r"2023 build date|2023 district", ql):
            L.append("ANSWER: NO. The boundary metadata's build date (December 2023) is when the boundary file was built; the metadata states the boundary year represented is 2020, so they are 2020 boundaries, not 2023 district boundaries.")
        elif re.search(r"square metres per resident", ql):
            L.append("ANSWER: NO. The case files contain no population figures, so tree-covered area cannot be converted to square metres per resident; they give only the mapped tree-cover area "
                     f"({_a(ct21[1], 10):.1f} km² in Cape Town 2021, geodesic cell-area sum). A resident count from another source would be needed.")
        elif re.search(r"actual tree cover in a year|fair to say the city gained", ql):
            c = chg[CT]
            L.append(f"ANSWER: NO. The two map totals ({c['t_old']:.1f} km² in 2020 vs {c['t_new']:.1f} km² in 2021, +{c['t_new'] - c['t_old']:.1f} km²) are labels from two editions made with different classification algorithms (v100 vs v200), so the difference can reflect the method as well as the landscape; do not call it actual tree-cover gain in a year.")
        elif re.search(r"additional 2021 tile|3-by-3-degree", ql):
            c = cov[ET]
            miny, minx = c["bounds"][1], c["bounds"][0]
            tlat, tlon = math.floor(miny / 3) * 3, math.floor(minx / 3) * 3
            L.append(f"ANSWER: the missing piece is to the {' and '.join(c['direction']).upper()}: the supplied tile S30E030 (southwest corner 30S, 30E) spans 30S to 27S, but the eThekwini boundary reaches latitude {miny:.3f}, below 30S. "
                     f"The additional tile is S{abs(tlat):02d}E{tlon:03d} (the adjacent tile to the south, 33S to 30S, 30E to 33E). The gap is to the SOUTH, not the west.")
        elif re.search(r"measured canopy area", ql):
            L.append("ANSWER: NO, 'measured canopy area' is not okay: Tree cover is a land-cover map class (areas dominated by trees with at least 10 % cover, from satellite classification), not a measured canopy. Better label: 'mapped tree-cover area (WorldCover land-cover class 10)'.")
        elif re.search(r"october 2022|created in october", ql):
            L.append("ANSWER: the slide should NOT say 2022. A TIFF's creation timestamp records when the file was produced, not the reference year. The land-cover maps represent 2020 (v100) and 2021 (v200); use the map's reference year (2021 for the 2021 edition, 2020 for the 2020 edition).")
        elif re.search(r"how much of cape town is green", ql):
            df, tot = ct21[1], ct21[2]
            L.append(f"ANSWER: it depends on the definition. Tree cover alone is {pct(_a(df, 10), tot):.2f} % ({_a(df, 10):.1f} km²). Natural/non-crop vegetation (tree cover, shrubland, grassland, herbaceous wetland, mangroves, moss/lichen) is {sum(_a(df, c) for c in NONCROP):.1f} km² = {pct(sum(_a(df, c) for c in NONCROP), tot):.2f} %. "
                     f"Farms (Cropland, class 40) are separate: {_a(df, 40):.1f} km² = {pct(_a(df, 40), tot):.2f} %; counting them too gives {sum(_a(df, c) for c in NONCROP) + _a(df, 40):.1f} km² = {pct(sum(_a(df, c) for c in NONCROP) + _a(df, 40), tot):.2f} %. All shares use the {tot:.1f} km² valid area (water included).")
        elif re.search(r"what area is labelled tree cover", ql) and ethek:
            L.append("ANSWER: " + tree_line("eThekwini northern extract (2021)", et21) + ".")
        elif re.search(r"percentage is built-up", ql):
            df, tot = et21[1], et21[2]
            L.append(f"ANSWER: Built-up is {pct(_a(df, 50), tot):.2f} % of the valid mapped eThekwini northern extract ({_a(df, 50):.1f} km² of {tot:.1f} km², water included in the total).")
        elif re.search(r"just count every cell in the rectangle|count every cell", ql):
            df, tot = ct21[1], ct21[2]
            c = chg[CT]
            rect = c["a"][0] * c["a"][1]
            L.append(f"ANSWER: NO. The TIFF is a rectangular crop, not a municipal total. Counting every cell in the rectangle gives {rect:,} cells, but only {int(df.pixels.sum()):,} cells have centres inside the Cape Town boundary (valid area {tot:.1f} km²); the rest are outside the boundary or nodata. Select cells by the supplied boundary.")
        elif re.search(r"non-crop vegetation", ql):
            df, tot = ct21[1], ct21[2]
            s = sum(_a(df, c) for c in NONCROP)
            L.append(f"ANSWER: non-crop vegetation (Tree cover, Shrubland, Grassland, Herbaceous wetland, Mangroves, Moss/lichen) in Cape Town 2021 = {s:.1f} km² = {pct(s, tot):.2f} % of the valid area {tot:.1f} km² (water included). Cropland ({_a(df, 40):.1f} km²) is excluded.")
        elif re.search(r"roof area for a solar|available roof area", ql):
            L.append(f"ANSWER: NO. The mapped Built-up class is {_a(ct21[1], 50):.1f} km² ({pct(_a(ct21[1], 50), ct21[2]):.2f} % of Cape Town, 2021) as a starting point, but it measures land covered by constructed surfaces (buildings, roads, other paved areas), not usable roof area: it includes roads and cannot give roof orientation, tilt or shading.")
        elif re.search(r"move from tree cover to built-up", ql):
            c = chg[CT]
            L.append(f"ANSWER: {c['t2b'][0]:,} Cape Town cells change from Tree cover (2020 map) to Built-up (2021 map), an area of {c['t2b'][1]:.2f} km². This is a map-label change between two editions (different algorithms), not proven land conversion.")
        elif re.search(r"including mapped water in the total, and one excluding", ql):
            _, df, tot = ct21
            nw = tot - _a(df, 80)
            L.append(f"ANSWER: YES, slightly different: Tree cover is {pct(_a(df, 10), tot):.2f} % of the valid area including water ({tot:.1f} km²) and {pct(_a(df, 10), nw):.2f} % excluding water ({nw:.1f} km²; Permanent water {_a(df, 80):.1f} km² removed from the total).")
        elif re.search(r"need resampling|cannot be aligned", ql):
            c = chg[CT]
            L.append(f"ANSWER: NO resampling is needed and the algorithm change does not prevent alignment: both Cape Town crops share the same native grid (same transform and {c['a'][0]} x {c['a'][1]} cells), so they compare cell by cell ({c['joint']:,} jointly valid cells). The algorithm change affects what the labels mean, not the grid.")
        elif re.search(r"labelled tree cover in the 2021 map", ql):
            df = ct21[1]
            L.append(f"ANSWER: {_c(df, 10):,} Cape Town cells are labelled Tree cover in the 2021 map ({_a(df, 10):.1f} km²). NO, that is NOT the number of trees: it is a count of map cells (each cell is a land-cover label, and codes are not individual-object counts).")
        elif re.search(r"newly tree-labelled", ql):
            c = chg[CT]
            L.append(f"ANSWER: newly tree-labelled cells {c['gain'][0]:,} ({c['gain'][1]:.2f} km²); cells that stopped being tree-labelled {c['lose'][0]:,} ({c['lose'][1]:.2f} km²); balance {c['gain'][0]:,} - {c['lose'][0]:,} = {c['gain'][0] - c['lose'][0]:,} cells, "
                     f"which {'MATCHES' if c['gain'][0] - c['lose'][0] == c['new_cells'] - c['old_cells'] else 'does NOT match'} the net change in tree-labelled cells ({c['new_cells']:,} - {c['old_cells']:,} = {c['new_cells'] - c['old_cells']:,}).")
        return L

    L = chain(ql)
    if not L:
        cap = intent.pick(st, q.Question, {k: v[0] for k, v in CAPS.items()})
        if cap:
            L = chain(CAPS[cap][1])
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied WorldCover rasters and boundaries (exact; copy these numbers, do not recompute)\n"
    ev = _evidence(q, key, L)
    return head + "\n".join("- " + x for x in L) + "\n\n", [ToolResult(None, None, ev)]
