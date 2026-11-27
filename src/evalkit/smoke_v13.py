"""EVALUATION-ONLY question set on Test sources (Outer Hebrides + Helsinki graph packs). Never train or tune a model on it.

Questions are NEW wordings (different studies, different quantities) around the v13 fact phases. Reference values come from
independent oracles (`oracles/oracle_heb.py`: plain rasterio/shapely/laspy; `oracles/oracle_hel.py`: plain sqlite3/json) that
share no code with `qaloop` or `citytools`, so this set tests correctness, not just wording.
Build: python -m evalkit.smoke_v13 <oracle_heb.json> <oracle_hel.json>  -> eval/sets/eval_v13smoke.parquet
"""
from __future__ import annotations
import json, sys
import pandas as pd
from .schema import Element

N = lambda name, v, unit=None, tol=0.0: Element(name, "number", v, unit, tol)
B = lambda name, v: Element(name, "bool", v)
D = lambda name, v: Element(name, "date", v)
P_HEB, P_HEB3, P_HEB_UG = ("buildings_energy__scotland-outer-hebrides-2019", "buildings_energy__scotland-outer-hebrides-2019__3",
                           "urban_greenery__scotland-outer-hebrides-2019")
P_HEL = "transport__authenticity-helsinki-citygml-osm"


def heb_cases(h):
    s = lambda n: h[n + " study"] if n + " study" in h else h[n]
    HC, SJ, IC, NP, EB = (s("Harbour-crossing"), s("Southern jetty"), h["Inspection corridor"], s("Northern pocket"), s("Eastern blocks"))
    L, T = h["LAZ"], h["TILE"]
    pr = h["PAIRS"]
    hs = pr["Harbour-crossing study|Southern jetty study"]; nh = pr["North quay study|Harbour-crossing study"]; ni = pr["North quay study|Inspection corridor"]
    r = lambda x, d=2: round(x, d)
    return [
        ("heb_ge6", P_HEB, "buildings_energy", "In the Harbour-crossing study, how many square metres of the selected raster support have a raw DSM-minus-DTM difference of at least 6 m, and what percentage of the selected pixels is that?",
         [N("area_m2", r(HC["ge6_m2"]), "m²", 0.5), N("pct", r(HC["ge6_pct"]), "%", 0.01)]),
        ("heb_mean", P_HEB, "buildings_energy", "For the Southern jetty study give the mean raw height difference and the mean admissible height difference, both to four decimals.",
         [N("raw_mean", r(SJ["raw_mean"], 4), "m", 0.0001), N("adm_mean", r(SJ["adm_mean"], 4), "m", 0.0001)]),
        ("heb_p95", P_HEB, "buildings_energy", "What is the 95th percentile of the admissible height difference inside the Inspection corridor, and how many selected pixels fail the admissibility rule?",
         [N("p95", r(IC["adm_p95"]), "m", 0.01), N("fail", IC["fail"], None, 0.5)]),
        ("heb_pts", P_HEB, "buildings_energy", "How many actual point records fall inside the Northern pocket study, and how many of them have classification code 9?",
         [N("points", NP["pts"], None, 0.5), N("code9", NP["pts_c9"], None, 0.5)]),
        ("heb_c2", P_HEB, "buildings_energy", "How many code-2 point records are selected by the Harbour-crossing study, and what is the 95th percentile of their Z values?",
         [N("code2", HC["pts_c2"], None, 0.5), N("z95", r(HC["c2_p95"]), "m", 0.01)]),
        ("heb_cls", P_HEB, "buildings_energy", "In the whole point file, how many records are code 2, how many are code 21, and what percentage of all records is code 2?",
         [N("c2", L["c2"], None, 0.5), N("c21", L["c21"], None, 0.5), N("c2_pct", r(L["c2"] / L["n"] * 100), "%", 0.01)]),
        ("heb_extremes", P_HEB, "buildings_energy", "What are the raw maximum and raw minimum height differences in the Southern jetty study?",
         [N("max", r(SJ["raw_max"]), "m", 0.01), N("min", r(SJ["raw_min"]), "m", 0.01)]),
        ("heb_union", P_HEB, "buildings_energy", "Could I add the Harbour-crossing study and the Southern jetty study to get their combined area at or above 6 m? Give the sum and the correct union.",
         [N("sum", r(hs["sum_ge6_m2"]), "m²", 0.5), N("union", r(hs["union_ge6_m2"]), "m²", 0.5)]),
        ("heb_area", P_HEB, "buildings_energy", "For the Inspection corridor, what are the polygon area and the selected raster support area in square metres, and what is the difference?",
         [N("poly", r(IC["poly_area"]), "m²", 0.05), N("support", r(IC["support_m2"]), "m²", 0.05), N("diff", r(abs(IC["support_m2"] - IC["poly_area"])), "m²", 0.05)]),
        ("heb_lowest", P_HEB, "buildings_energy", "Which study has the lowest share of raw differences at or above 6 m, and what is that share?",
         [Element("study", "text", "Northern pocket", None, None, ["Northern pocket study"]), N("pct", r(NP["ge6_pct"]), "%", 0.01)]),
        ("heb_neg", P_HEB, "buildings_energy", "How many valid DSM and DTM pixel pairs have a DSM-minus-DTM value below zero, and what percentage of the tile's valid pairs is that?",
         [N("neg", h["TILE"]["neg"], None, 0.5), N("pct", r(h["TILE"]["neg_pct"]), "%", 0.01)]),
        ("heb_eb", P_HEB, "buildings_energy", "In the Eastern blocks study what is the mean raw height difference and what percentage of the selected pixels is at or above 6 m?",
         [N("mean", r(EB["raw_mean"]), "m", 0.01), N("pct", r(EB["ge6_pct"]), "%", 0.01)]),
        ("heb_header", P_HEB_UG, "urban_greenery", "What point count does the LAZ header declare, and what is the minimum Z in the header?",
         [N("count", L["hdr"], None, 0.5), N("zmin", r(L["zmin"]), "m", 0.01)]),
        ("heb_pair", P_HEB3, "buildings_energy", "What is the combined audit cost of the North quay study and the Inspection corridor, and what distinct area at or above 6 m do they cover together?",
         [N("cost", r(ni["cost"]), None, 0.01), N("union", r(ni["union_ge6_m2"]), "m²", 0.5)]),
        ("heb_pair2", P_HEB3, "buildings_energy", "If we audit the North quay study and the Harbour-crossing study together, what is the total cost, and does it fit a 23,000-unit budget?",
         [N("cost", r(nh["cost"]), None, 0.01), B("fits", nh["cost"] <= 23000)]),
    ]


def hel_cases(o):
    r2 = lambda x: round(x, 2)
    ha = lambda b: (b[2] - b[0]) * (b[3] - b[1]) / 1e4
    rel = lambda i: o["rel_" + i][0][2]["bbox"]
    f = o["focus_props"]
    return [
        ("hel_bld", P_HEL, "buildings_energy", "How many nodes carry the exact Building label, and how many distinct CityGML IDs remain after stripping the double-underscore suffix?",
         [N("records", o["n_Building"], None, 0.5), N("distinct", o["norm_ids"], None, 0.5)]),
        ("hel_osmb", P_HEL, "buildings_energy", "How many OsmBuilding records are in the graph, and is that the same population as the CityGML Building records?",
         [N("osmbuilding", o["n_OsmBuilding"], None, 0.5), B("same", False)]),
        ("hel_roadtype", P_HEL, "transport", "What are the OsmRoad record counts for ways and for relations?",
         [N("ways", o["road_types"]["way"], None, 0.5), N("relations", o["road_types"]["relation"], None, 0.5)]),
        ("hel_water", P_HEL, "urban_greenery", "How many OsmWater and how many OsmLandUse records does the snapshot hold?",
         [N("water", o["n_OsmWater"], None, 0.5), N("landuse", o["n_OsmLandUse"], None, 0.5)]),
        ("hel_enr", P_HEL, "buildings_energy", "What share of the Building records has at least one ENRICHED_BY link, and how many Building records is that?",
         [N("pct", o["enr_pct"], "%", 0.01), N("buildings", o["enr_bld"], None, 0.5)]),
        ("hel_enr2", P_HEL, "buildings_energy", "How many ENRICHED_BY edges exist, and how many distinct OSM objects do they point to?",
         [N("edges", o["enr_edges"], None, 0.5), N("osm", o["enr_osm"], None, 0.5)]),
        ("hel_height", P_HEL, "buildings_energy", "What is the mean measured_height over Building records that have one, and how many records lack it?",
         [N("mean", o["mh_mean"], "m", 0.01), N("missing", o["mh_missing"], None, 0.5)]),
        ("hel_lamp", P_HEL, "transport", "How many OsmRoad records have osm_highway equal to street_lamp?",
         [N("lamps", o["street_lamp"], None, 0.5)]),
        ("hel_done", P_HEL, "buildings_energy", "What completion date (valmistunut) does the Lautatarhankatu 10 record carry, and is the 2016 creation_date the completion date?",
         [D("valmistunut", f["valmistunut"]), B("creation_is_completion", False)]),
        ("hel_levels", P_HEL, "buildings_energy", "How many storeys does the Lautatarhankatu 10 record give in kerroksia, and what does the linked OSM building:levels say?",
         [N("kerroksia", 6, None, 0.5), N("osm_levels", 7, None, 0.5)]),
        ("hel_mh", P_HEL, "buildings_energy", "For Lautatarhankatu 10, what is the stored measured_height, and does the 27.52 roof value replace it?",
         [N("measured_height", f["measured_height"], "m", 0.01), B("replace", False)]),
        ("hel_shared", P_HEL, "buildings_energy", "How many Building records are enriched by the same OSM object as Lautatarhankatu 10?",
         [N("shared", o["focus_osm_shared"][0], None, 0.5)]),
        ("hel_rel1", P_HEL, "urban_greenery", "What is the bounding-rectangle area of relation 64489 in hectares, and is that the actual green area?",
         [N("ha", r2(ha(rel("64489"))), "ha", 0.05), B("actual_area", False)]),
        ("hel_rel2", P_HEL, "urban_greenery", "What bounding-box area in hectares does relation 76186 have?",
         [N("ha", r2(ha(rel("76186"))), "ha", 0.05)]),
        ("hel_dsbox", P_HEL, "buildings_energy", "Does the Dataset node's bounding box contain all Building records, so I can use it as the map extent?",
         [B("contains_all", False)]),
        ("hel_veg", P_HEL, "urban_greenery", "How many OsmVegetation records are in the snapshot, and is that a tree count?",
         [N("veg", o["veg"], None, 0.5), B("tree_count", False)]),
        ("hel_poi", P_HEL, "transport", "How many OsmPOI and how many OsmFurniture records are in the extract?",
         [N("poi", o["n_OsmPOI"], None, 0.5), N("furniture", o["n_OsmFurniture"], None, 0.5)]),
    ]


def build(heb_json, hel_json, out="eval/sets"):
    from citytools.core import questions
    Q = questions().reset_index(drop=True); Q = Q[Q.Split == "Test"]
    h, o = json.load(open(heb_json)), json.load(open(hel_json))
    rows = []
    for tid, pack, dom, q, els in heb_cases(h) + hel_cases(o):
        ref = Q[Q.pack_id == pack].iloc[0]
        rows.append(dict(ID=f"v13-{tid}", Case_ID=f"v13-{pack[-12:]}", Domain=dom, pack_id=pack, Question=q, Context=ref.Context,
                         Source_IDs=list(ref.Source_IDs), Answer="", Evidence=[], elements=[e.to_dict() for e in els],
                         qtype=tid.split("_")[0], template_id=tid, seed=0, generator_version="v13smoke-1", Split="EvalTestSrc"))
    df = pd.DataFrame(rows)
    df["elements"] = df.elements.apply(json.dumps)
    df.to_parquet(f"{out}/eval_v13smoke.parquet", index=False)
    return df


if __name__ == "__main__":
    import os; os.environ.setdefault("CITYTOOLS_PROJECT", ".")
    print(len(build(sys.argv[1], sys.argv[2])))
