"""Buildings & energy generators — Helsinki-region energy workbook (Train family hsy-energy-2024).

Convention (Train Context): use stored numeric values at full precision; display rounds to whole GWh;
intermediates unrounded; GWh and percentages to two decimals.
"""
from __future__ import annotations

import random

from citytools.core import pct_change, round_half_up as r2, share

from .schema import Element, anchor
from .structures import HSY_CITIES, PACK_HSY, hsy_long

CONTEXT = ("Use the stored numeric cell values, including their decimal precision; the workbook's display format rounds "
           "them to whole GWh. Keep intermediate calculations unrounded. Report GWh values and percentages to two decimal "
           "places unless the question specifies otherwise.")
SHEET = "Tulokset"


def _row(area, block, label, year, per_capita=False):
    d = hsy_long()
    r = d[(d.area == area) & (d.block == block) & (d.label == label) & (d.year == year) & (d.per_capita == per_capita)]
    if r.empty or r.stored.isna().all():
        raise LookupError((area, block, label, year))
    return r.iloc[0]


def _a(r):
    return anchor(r.src, r.file, r.cell)


def _ev(r, claim=None):
    return f"{r.src} | {r.file}, sheet {SHEET}, cell {r.cell} | {claim or f'{r.label} {r.area} {r.year}: {r.stored:.4f}'}"


def _years(rng, k=2, lo=2000):
    ys = sorted(y for y in hsy_long().year.unique() if y >= lo)
    return sorted(rng.sample(ys, k))


def _f(x):
    return f"{r2(x):,.2f}"                  # HALF_UP, identical to the element value


def change_between_years(rng):
    area = rng.choice(HSY_CITIES[:3] + ["PKS"])
    block, label = rng.choice([("fuel", "Yhteensä"), ("sector", "Asuminen"), ("sector", "Palvelut"), ("fuel", "Kaukolämpö"),
                               ("fuel", "Liikenne")])
    y1, y2 = _years(rng)
    a, b = _row(area, block, label, y1), _row(area, block, label, y2)
    d, p = b.stored - a.stored, pct_change(a.stored, b.stored)
    name = "the metropolitan area (PKS)" if area == "PKS" else area
    q = (f"How much did {a.label_en} energy consumption in {name} change from {y1} to {y2}, in GWh and as a percentage? "
         f"Use the attached HSY workbook.")
    ans = f"It changed by {_f(d)} GWh ({_f(p)}%), from {_f(a.stored)} GWh in {y1} to {_f(b.stored)} GWh in {y2}."
    el = [Element("change_gwh", "number", r2(d), "GWh", 0.005, anchors=[_a(a), _a(b)]),
          Element("change_pct", "number", r2(p), "%", 0.005, anchors=[_a(a), _a(b)])]
    return q, ans, [_ev(a), _ev(b)], el, "calc", [a.src]


def sector_share(rng):
    area = rng.choice(HSY_CITIES)
    sector = rng.choice(["Asuminen", "Palvelut", "Teollisuus"])
    y = rng.choice(_years(rng, 3))
    part, tot = _row(area, "sector", sector, y), _row(area, "sector", "Yhteensä", y)
    s = share(part.stored, tot.stored)
    q = f"What share of {area}'s total energy consumption in {y} came from the {part.label_en} sector?"
    ans = f"The {part.label_en} sector accounted for {_f(s)}% of {area}'s total energy consumption in {y}."
    el = [Element("share", "number", r2(s), "%", 0.005, anchors=[_a(part), _a(tot)])]
    return q, ans, [_ev(part), _ev(tot)], el, "calc", [part.src]


def share_gap(rng):
    c1, c2 = rng.sample(HSY_CITIES[:3], 2)
    sector = rng.choice(["Asuminen", "Palvelut"])
    y = rng.choice(_years(rng, 3))
    vals = {}
    for c in (c1, c2):
        p, t = _row(c, "sector", sector, y), _row(c, "sector", "Yhteensä", y)
        vals[c] = (p, t, share(p.stored, t.stored))
    hi = max(vals, key=lambda k: vals[k][2])
    gap = abs(vals[c1][2] - vals[c2][2])
    label = vals[c1][0].label_en
    q = (f"Compare the {label} sector's share of total energy use in {c1} and {c2} for {y}. What was each share, and "
         f"which city's was higher, by how many percentage points?")
    ans = (f"{label.capitalize()} was {_f(vals[c1][2])}% of {c1}'s total and {_f(vals[c2][2])}% of {c2}'s. "
           f"{hi}'s share was higher by {_f(gap)} percentage points.")
    ev = [_ev(vals[c][i]) for c in (c1, c2) for i in (0, 1)]
    el = [Element(f"{c1} share", "number", r2(vals[c1][2]), "%", 0.005, anchors=[_a(vals[c1][0]), _a(vals[c1][1])]),
          Element(f"{c2} share", "number", r2(vals[c2][2]), "%", 0.005, anchors=[_a(vals[c2][0]), _a(vals[c2][1])]),
          Element("higher", "text", hi, aliases=[hi], anchors=[_a(vals[hi][0])]),
          Element("gap_pp", "number", r2(gap), "percentage points", 0.005, anchors=[_a(vals[c1][0]), _a(vals[c2][0])])]
    return q, ans, ev, el, "calc", [vals[c1][0].src]


def largest_increase(rng):
    y1, y2 = _years(rng, lo=2005)
    res = {}
    for c in HSY_CITIES[:3]:
        a, b = _row(c, "fuel", "Yhteensä", y1), _row(c, "fuel", "Yhteensä", y2)
        res[c] = (a, b, b.stored - a.stored, pct_change(a.stored, b.stored))
    by_gwh = max(res, key=lambda k: res[k][2])
    by_pct = max(res, key=lambda k: res[k][3])
    q = (f"Across Helsinki, Espoo and Vantaa, which city had the largest change in total energy consumption from {y1} "
         f"to {y2} in GWh, and which had the largest percentage change? Give the city and value for each.")
    ans = (f"By GWh: {by_gwh}, {_f(res[by_gwh][2])} GWh. By percentage: {by_pct}, {_f(res[by_pct][3])}%.")
    ev = [_ev(res[c][i]) for c in res for i in (0, 1)]
    el = [Element("city_gwh", "text", by_gwh, aliases=[by_gwh], anchors=[_a(res[by_gwh][0]), _a(res[by_gwh][1])]),
          Element("gwh", "number", r2(res[by_gwh][2]), "GWh", 0.005, anchors=[_a(res[by_gwh][0]), _a(res[by_gwh][1])]),
          Element("city_pct", "text", by_pct, aliases=[by_pct], anchors=[_a(res[by_pct][0]), _a(res[by_pct][1])]),
          Element("pct", "number", r2(res[by_pct][3]), "%", 0.005, anchors=[_a(res[by_pct][0]), _a(res[by_pct][1])])]
    return q, ans, ev, el, "calc", [res[by_gwh][0].src]


def display_trap(rng):
    """Stored vs displayed: the slide used whole-GWh display values; does the 2-dp answer change?"""
    for _ in range(50):
        area = rng.choice(HSY_CITIES[:3])
        y1, y2 = _years(rng)
        a, b = _row(area, "fuel", "Yhteensä", y1), _row(area, "fuel", "Yhteensä", y2)
        da = float(b.display.replace(",", "")) - float(a.display.replace(",", ""))
        ds = b.stored - a.stored
        if abs(r2(da) - r2(ds)) >= 0.01:
            break
    q = (f"A slide says {area}'s total energy consumption changed by {da:,.0f} GWh between {y1} and {y2}, computed from "
         f"the whole-GWh figures shown in the workbook. Is that the exact figure under the stored-value convention? "
         f"Give the change to two decimals.")
    ans = (f"No. Using the stored values the change is {_f(ds)} GWh; the slide's {da:,.0f} GWh comes from rounded "
           f"display values.")
    el = [Element("slide_exact", "bool", False, claim="the slide's figure is exact", anchors=[_a(a), _a(b)]),
          Element("change_gwh", "number", r2(ds), "GWh", 0.005, anchors=[_a(a), _a(b)])]
    return q, ans, [_ev(a), _ev(b)], el, "trap", [a.src]


def per_capita_unit_trap(rng):
    area = rng.choice(HSY_CITIES[:3] + ["PKS"])
    y = rng.choice(_years(rng, 3))
    r = _row(area, "fuel", "Yhteensä", y, per_capita=True)
    name = "the metropolitan area (PKS)" if area == "PKS" else area
    q = (f"Someone reads the per-resident block of the HSY workbook as GWh per resident. What is {name}'s {y} total "
         f"energy use per resident, and in what unit?")
    ans = (f"The per-resident block is in kWh per resident, not GWh: {name}'s {y} total was {_f(r.stored)} kWh per "
           f"resident.")
    hdr = anchor(r.src, r.file, "AC1")
    el = [Element("unit_is_gwh", "bool", False, claim="the per-resident values are in GWh", anchors=[hdr]),
          Element("value", "number", r2(r.stored), "kWh", 0.005, anchors=[_a(r)])]
    ev = [_ev(r), f"{r.src} | {r.file}, sheet {SHEET}, cell AC1 | Asukasta kohti (kWh)"]
    return q, ans, ev, el, "trap", [r.src]


def missing_year(rng):
    y = rng.choice([1991, 1993, 1995, 1997, 1999])
    area = rng.choice(HSY_CITIES[:3])
    r1990, r2000 = _row(area, "fuel", "Yhteensä", 1990), _row(area, "fuel", "Yhteensä", 2000)
    q = f"What was {area}'s total energy consumption in {y}, according to the HSY workbook?"
    ans = (f"The workbook cannot give this: it covers 1990 and then 2000–2024, so there is no {y} value. "
           f"(It shows {_f(r1990.stored)} GWh for 1990 and {_f(r2000.stored)} GWh for 2000.)")
    el = [Element("insufficient", "regex", [r"cannot|can't|not (available|included|covered)|no .{0,20}value|does not (contain|include|cover)",
                                              r"1990 and (then )?2000"], anchors=[anchor(r1990.src, r1990.file, "B2"), anchor(r2000.src, r2000.file, "C2")])]
    ev = [f"{r1990.src} | {r1990.file}, sheet {SHEET}, cells B2:C2 | years 1990, 2000"]
    return q, ans, ev, el, "trap", [r1990.src]


def pks_consistency(rng):
    y = rng.choice(_years(rng, 3))
    label = rng.choice(["Yhteensä", "Asuminen"])
    block = "fuel" if label == "Yhteensä" else "sector"
    parts = [_row(c, block, label, y) for c in HSY_CITIES]
    pks = _row("PKS", block, label, y)
    diff = pks.stored - sum(p.stored for p in parts)
    ok = abs(diff) < 0.005
    q = (f"Do the four municipalities' {parts[0].label_en} figures for {y} add up to the metropolitan-area (PKS) "
         f"figure? Give the difference in GWh (PKS minus the sum).")
    ans = (("Yes" if ok else "No") + f". The four municipalities sum to {_f(sum(p.stored for p in parts))} GWh and PKS "
           f"is {_f(pks.stored)} GWh, a difference of {_f(diff)} GWh.")
    el = [Element("adds_up", "bool", ok, claim="the municipalities add up to PKS", anchors=[_a(pks)] + [_a(p) for p in parts]),
          Element("difference", "number", r2(diff), "GWh", 0.005, anchors=[_a(pks)] + [_a(p) for p in parts])]
    return q, ans, [_ev(pks)] + [_ev(p) for p in parts], el, "reconcile", [pks.src]


TEMPLATES = {"hsy.change": (change_between_years, 10), "hsy.sector_share": (sector_share, 10),
             "hsy.share_gap": (share_gap, 9), "hsy.largest_increase": (largest_increase, 7),
             "hsy.display_trap": (display_trap, 12), "hsy.per_capita_unit": (per_capita_unit_trap, 10),
             "hsy.missing_year": (missing_year, 9), "hsy.pks_consistency": (pks_consistency, 10)}
DOMAIN, PACK, CONTEXTS = "buildings_energy", PACK_HSY, {"default": CONTEXT}
