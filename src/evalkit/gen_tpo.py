"""Urban greenery generators — Liverpool tree-preservation files (Train family liverpool-tpo-2026).

Conventions (pack guide + Train Contexts): select the exact named file; formats are not row-for-row copies;
preserve nulls and geometry; planar measures in British National Grid (EPSG:27700) metres; no repair.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from citytools import spatial, tables
from citytools.core import days_between, find_source, round_half_up as r2, src_file, to_date

from .schema import Element, anchor
from .structures import PACK_TPO

CONTEXT = ("Use the supplied frozen Liverpool tree-preservation files, selecting the exact named file and its recorded "
           "fields. Different formats must not be assumed to be row-for-row copies. Preserve source references, versions, "
           "nulls and geometry; do not replace the supplied records with a live register.")
CONTEXT_GEOM = ("Organiser-authored request; calculate valid published geometry in British National Grid metres without "
                "repairing or replacing it. Round derived figures to two decimals.")


def S(pattern):
    return find_source(PACK_TPO, pattern)


def _long_date(d):
    d = to_date(d)
    return f"{d.day} {d.strftime('%B %Y')}"


def zone_area(rng):
    src = S(r"^zones-")
    z = spatial.load(src)
    z = z[z["_valid"]]
    r = z.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    a = spatial.area(src, crs=27700, unit="ha", key="reference", reference=r.reference)
    q = (f"Give the area of Liverpool zone {r.reference} in hectares, rounded to two decimals, from its published "
         f"geometry in {src_file(src)}, calculated in British National Grid metres.")
    ans = f"Zone {r.reference} covers {r2(a.value):.2f} hectares, from its published geometry in British National Grid metres."
    el = [Element("area_ha", "number", r2(a.value, 2), "ha", 0.005, anchors=[anchor(src, src_file(src), r.reference)])]
    return q, ans, a.evidence_lines(), el, "spatial", [src], CONTEXT_GEOM


def tree_distance(rng):
    src = S(r"^trees-2026")
    g = spatial.load(src)
    order = rng.choice(sorted(g["tree-preservation-order"].dropna().value_counts().loc[lambda s: s >= 2].index))
    sub = g[g["tree-preservation-order"] == order].sample(2, random_state=rng.randint(0, 10**6))
    p = sub.to_crs(27700).geometry
    d = float(p.iloc[0].distance(p.iloc[1]))
    a, b = sub.reference.iloc[0], sub.reference.iloc[1]
    q = (f"In {src_file(src)}, how far apart are trees {a} and {b} (both in {order}), in metres, measured in British "
         f"National Grid?")
    ans = f"Trees {a} and {b} are {r2(d):,.2f} m apart in British National Grid."
    anchors = [anchor(src, src_file(src), a), anchor(src, src_file(src), b)]
    el = [Element("distance_m", "number", r2(d), "m", 0.005, anchors=anchors),
          Element("crs_consistency", "crs_consistency", "27700", anchors=anchors)]
    ev = [f"{src} | {src_file(src)}, reference={a} | point geometry", f"{src} | {src_file(src)}, reference={b} | point geometry"]
    return q, ans, ev, el, "spatial", [src], CONTEXT_GEOM


def made_confirmed_days(rng):
    src = S(r"^trees-dataset")
    t = tables.table(src)
    ok = t[(t.made_date.str.strip() != "") & (t.confirmed_date.str.strip() != "")]
    r = ok.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    n = days_between(r.made_date, r.confirmed_date)
    q = (f"For {r.reference} in {src_file(src)}, what were the made and confirmed dates, and how many calendar days "
         f"elapsed between them, excluding the starting day?")
    ans = (f"{r.reference} was made on {_long_date(r.made_date)} and confirmed on {_long_date(r.confirmed_date)}: "
           f"{n} calendar days, excluding the starting day.")
    an = [anchor(src, src_file(src), r.reference)]
    el = [Element("made", "date", str(to_date(r.made_date)), anchors=an),
          Element("confirmed", "date", str(to_date(r.confirmed_date)), anchors=an),
          Element("days", "number", n, "days", 0, anchors=an)]
    return q, ans, [f"{src} | {src_file(src)}, line {r['_line']}, reference={r.reference} | made_date and confirmed_date"], el, "date", [src], CONTEXT


def missing_confirmation(rng):
    src = S(r"^trees-dataset")
    t = tables.table(src)
    m = t[(t.made_date.str.strip() != "") & (t.confirmed_date.str.strip() == "") & (t.reference.str.strip() != "")]
    r = m.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    q = (f"How many days passed between the made and confirmed dates of {r.reference} in {src_file(src)}? If either "
         f"date is missing, say so rather than estimating.")
    ans = (f"It cannot be calculated from this file: {r.reference} has a made date ({_long_date(r.made_date)}) but its "
           f"confirmed_date is blank.")
    an = [anchor(src, src_file(src), r.reference)]
    el = [Element("insufficient", "regex", [r"cannot|can't|not (possible|recorded)|no confirm|unable",
                                              r"blank|missing|empty|not recorded|null"], anchors=an),
          Element("made", "date", str(to_date(r.made_date)), anchors=an)]
    return q, ans, [f"{src} | {src_file(src)}, line {r['_line']}, reference={r.reference} | confirmed_date blank"], el, "trap", [src], CONTEXT


def blanks_count(rng):
    src = S(r"^trees-dataset")
    col = rng.choice(["confirmed_date", "made_date", "end_date"])
    b = tables.blanks(src, col)
    t = tables.table(src)
    q = (f"How many rows of {src_file(src)} have no {col} recorded? Should a missing {col} be read as a particular date?")
    ans = (f"{b.value} of {len(t)} rows have a blank {col}. No — a blank is a missing value, not a date, so it should not "
           f"be filled in or read as any particular date.")
    an = [anchor(src, src_file(src), col)]
    el = [Element("blank_rows", "number", b.value, "rows", 0, anchors=an),
          Element("blank_is_date", "bool", False, claim="a missing value can be read as a date", anchors=an)]
    return q, ans, [f"{src} | {src_file(src)}, column {col} | {b.value} blank of {len(t)} rows"], el, "reconcile", [src], CONTEXT


def trees_in_order(rng):
    src = S(r"^trees-2026")
    g = spatial.load(src)
    vc = g["tree-preservation-order"].value_counts()
    order = rng.choice(sorted(vc[vc >= 2].index))
    n = int(vc[order])
    q = f"How many individual tree points does {src_file(src)} list for order {order}?"
    ans = f"{src_file(src)} lists {n} tree points with tree-preservation-order {order}."
    el = [Element("trees", "number", n, "tree", 0, anchors=[anchor(src, src_file(src), order)])]
    return q, ans, [f"{src} | {src_file(src)}, tree-preservation-order={order} | {n} features"], el, "lookup", [src], CONTEXT


def zone_types(rng):
    src = S(r"^zones-")
    z = spatial.load(src)
    order = rng.choice(sorted(z["tree-preservation-order"].dropna().unique()))
    sub = z[z["tree-preservation-order"] == order]
    vc = sub["tree-preservation-zone-type"].value_counts()
    q = f"How many zones does {src_file(src)} record for {order}, and of which zone types?"
    parts = ", ".join(f"{v} {k}" for k, v in vc.items())
    ans = f"{order} has {len(sub)} zone(s) in {src_file(src)}: {parts}."
    an = [anchor(src, src_file(src), order)]
    el = [Element("zones", "number", len(sub), "zone", 0, anchors=an)] + \
         [Element(f"type {k}", "regex", [rf"{v}\s+{k}|{k}\D{{0,15}}{v}\b"], anchors=an) for k, v in vc.items()]
    return q, ans, [f"{src} | {src_file(src)}, tree-preservation-order={order} | {parts}"], el, "lookup", [src], CONTEXT


def csv_vs_geojson(rng):
    a_src, b_src = S(r"^tpo-trees\.csv"), S(r"^trees-2026")
    k = tables.compare_keys(a_src, "reference", spatial.load(b_src), "reference", "csv", "geojson")
    v = k.value
    q = (f"Can {src_file(a_src)} and {src_file(b_src)} be joined row-for-row on their reference values? How many "
         f"references appear only in each file?")
    ans = (f"No. The reference sets differ: {v['only_csv']} references appear only in {src_file(a_src)} and "
           f"{v['only_geojson']} only in {src_file(b_src)}, so the files are not row-for-row copies.")
    an = [anchor(a_src, src_file(a_src), "reference"), anchor(b_src, src_file(b_src), "reference")]
    el = [Element("joinable", "bool", False, claim="the files can be joined row-for-row", anchors=an),
          Element("only_csv", "number", v["only_csv"], "references", 0, anchors=an),
          Element("only_geojson", "number", v["only_geojson"], "references", 0, anchors=an)]
    ev = [f"{a_src} | {src_file(a_src)}, reference column | {v['distinct_csv']} distinct",
          f"{b_src} | {src_file(b_src)}, reference | {v['distinct_geojson']} distinct"]
    return q, ans, ev, el, "reconcile", [a_src, b_src], CONTEXT


def group_entry_iso(rng):
    src = S(r"^tpo-groups")
    t = tables.table(src)
    t = t[t["entry-date"].str.match(r"\d{2}/\d{2}/\d{4}$")]
    r = t.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    d = pd.to_datetime(r["entry-date"], format="%d/%m/%Y").date()
    q = (f"In {src_file(src)}, what is the entry date of group {r.reference}? The file writes dates day-first; give it "
         f"as an ISO date (YYYY-MM-DD).")
    ans = f"The entry date of {r.reference} is {d.isoformat()} ({_long_date(d)}); the file records it as {r['entry-date']}."
    an = [anchor(src, src_file(src), r.reference)]
    el = [Element("entry_date", "date", d.isoformat(), anchors=an)]
    return q, ans, [f"{src} | {src_file(src)}, line {r['_line']}, reference={r.reference} | entry-date {r['entry-date']}"], el, "date", [src], CONTEXT



def register_vs_layer_orders(rng):
    """Orders in the register (trees-dataset) with no features in a spatial layer, and the reverse."""
    reg = S(r"^trees-dataset")
    layer_src = rng.choice([S(r"^trees-2026"), S(r"^zones-")])
    r = tables.table(reg)
    orders_reg = set(r.reference[r.reference.str.strip() != ""])
    g = spatial.load(layer_src)
    orders_lay = set(g["tree-preservation-order"].dropna().astype(str))
    only_reg, only_lay = sorted(orders_reg - orders_lay), sorted(orders_lay - orders_reg)
    q = (f"How many orders in {src_file(reg)} have no features in {src_file(layer_src)}, and how many orders appear in "
         f"{src_file(layer_src)} but not in the register? Can the register's order count be used as the layer's?")
    ans = (f"{len(only_reg)} register orders have no features in {src_file(layer_src)}, and {len(only_lay)} orders in "
           f"{src_file(layer_src)} are not in the register. No — the two files cover different populations, so one "
           f"file's count cannot stand in for the other's.")
    an = [anchor(reg, src_file(reg), "reference"), anchor(layer_src, src_file(layer_src), "tree-preservation-order")]
    el = [Element("only_register", "number", len(only_reg), "orders", 0, anchors=an),
          Element("only_layer", "number", len(only_lay), "orders", 0, anchors=an),
          Element("interchangeable", "bool", False, claim="one file's count stands in for the other's", anchors=an)]
    ev = [f"{reg} | {src_file(reg)}, reference column | {len(orders_reg)} orders",
          f"{layer_src} | {src_file(layer_src)}, tree-preservation-order | {len(orders_lay)} orders"]
    return q, ans, ev, el, "reconcile", [reg, layer_src], CONTEXT

TEMPLATES = {"tpo.zone_area": (zone_area, 11), "tpo.tree_distance": (tree_distance, 8),
             "tpo.made_confirmed_days": (made_confirmed_days, 8), "tpo.missing_confirmation": (missing_confirmation, 12),
             "tpo.blanks_count": (blanks_count, 3), "tpo.trees_in_order": (trees_in_order, 9),
             "tpo.zone_types": (zone_types, 9), "tpo.csv_vs_geojson": (csv_vs_geojson, 1),
             "tpo.group_entry_iso": (group_entry_iso, 6),
             "tpo.register_vs_layer": (register_vs_layer_orders, 2)}
DOMAIN, PACK, CONTEXTS = "urban_greenery", PACK_TPO, {"default": CONTEXT}
