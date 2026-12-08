"""Failure-type eval set (`eval_fail`) — Train families only (dft-bus-2026, hsy-energy-2024, liverpool-tpo-2026).

Purpose: measure, on questions whose answers are computed by citytools, the failure types seen when reading Test
answers by hand, so that changes to the prompt, tools or answer rules can be accepted or rejected on evidence.
It is a TEST set for the agent; nothing here trains or tunes a model, and no Test question, source or answer is used.

Failure types (what goes wrong with a 2B model that has the right numbers in front of it)
  A  omitted    question asks for several items; the answer drops one
  B  wrongline  question asks for the highest AND lowest (or one item of a ranked list); the answer quotes the wrong one
  C  premise    a claim in the question is false (or true); the answer must judge it and give the source value
  D  decline    value present vs absent: over-declining and over-answering are both wrong
  E  digits     sums / long figures: dropped digits, wrong unit
  F  verdict    a yes/no that depends on two numbers; the answer flips it

Split: each template belongs to `dev` (used while tuning) or `held` (only checked to accept a change). The split is by
TEMPLATE, not by instance, so a change that only fits dev wording does not pass.
"""
from __future__ import annotations

import random
import re

from citytools import spatial, tables
from citytools.core import days_between, find_source, pct_change, round_half_up as r2, src_file, to_date

from . import gen_bus as B, gen_hsy as H, gen_tpo as T
from .schema import Element, anchor
from .structures import HSY_CITIES, PACK_BUS, PACK_HSY, PACK_TPO, bus_catalogue, unit_of

NEG = r"\b(no|not|isn't|is not|incorrect|wrong|false|cannot|can't|does not|doesn't|inconsistent|differs?)\b"


def _num_tol(*displays):
    return sum(B._tol(d) for d in displays)


def _decimals(display):
    d = str(display).replace(",", "")
    return len(d.split(".")[1]) if "." in d else 0


def _series(rng, **kw):
    """A DfT series whose measure has a readable name (not just a currency sign)."""
    for _ in range(40):
        s = B._pick_series(rng, **kw)
        if re.search(r"[a-z]{4}", unit_of(s.measure.iloc[0])[0]):
            return s
    raise ValueError("no readable series")


# =============================================================================================== transport
def bus_two_places(rng):                                                                               # A
    s = _series(rng, regions_only=True)
    y = rng.choice(sorted(s.year.unique()))
    r1, r2_ = rng.sample(sorted(set(s.area) & set(B.REGIONS)), 2)
    a = s[(s.area == r1) & (s.year == y)].iloc[0]
    b = s[(s.area == r2_) & (s.year == y)].iloc[0]
    what, unit = unit_of(a.measure)
    hi, lo = (a, b) if a.num >= b.num else (b, a)
    gap = hi.num - lo.num
    nd = max(_decimals(a.display), _decimals(b.display))
    q = (f"In {a.file} (sheet {a.sheet}), what was the {what} for {r1} and for {r2_} in the year ending March {y}? "
         f"Which was higher, and by how much?")
    ans = (f"{r1}: {a.display}; {r2_}: {b.display} ({unit}). {hi.area} was higher, by {gap:,.{nd}f} ({unit}).")
    an = lambda r: [B._a(r)]
    el = [Element(f"{r1} value", "number", a.num, B.unit_alias(unit), B._tol(a.display), anchors=an(a)),
          Element(f"{r2_} value", "number", b.num, B.unit_alias(unit), B._tol(b.display), anchors=an(b)),
          Element("higher", "text", hi.area, aliases=[hi.area], anchors=an(hi)),
          Element("gap", "number", round(gap, nd), B.unit_alias(unit), _num_tol(a.display, b.display), anchors=an(a) + an(b))]
    return q, ans, [B._ev(a), B._ev(b)], el, "calc", [a.src]


def bus_rank_gap(rng):                                                                                 # B
    s = _series(rng, regions_only=True)
    y = rng.choice(sorted(s.year.unique()))
    sy = s[(s.year == y) & s.area.isin(B.REGIONS)]
    hi, lo = sy.loc[sy.num.idxmax()], sy.loc[sy.num.idxmin()]
    if hi.area == lo.area:
        raise ValueError("flat")
    what, unit = unit_of(hi.measure)
    nd = max(_decimals(hi.display), _decimals(lo.display))
    gap = hi.num - lo.num
    q = (f"Among the nine English regions in {hi.file} (sheet {hi.sheet}), which had the highest {what} in the year "
         f"ending March {y} and which the lowest? Give both figures and the difference between them.")
    ans = (f"Highest: {hi.area}, {hi.display}. Lowest: {lo.area}, {lo.display} ({unit}). The difference is {gap:,.{nd}f}.")
    el = [Element("highest region", "text", hi.area, aliases=[hi.area], anchors=[B._a(hi)]),
          Element("highest value", "number", hi.num, B.unit_alias(unit), B._tol(hi.display), anchors=[B._a(hi)]),
          Element("lowest region", "text", lo.area, aliases=[lo.area], anchors=[B._a(lo)]),
          Element("lowest value", "number", lo.num, B.unit_alias(unit), B._tol(lo.display), anchors=[B._a(lo)]),
          Element("difference", "number", round(gap, nd), B.unit_alias(unit), _num_tol(hi.display, lo.display),
                  anchors=[B._a(hi), B._a(lo)])]
    return q, ans, [B._ev(hi), B._ev(lo)], el, "calc", [hi.src]


def bus_false_claim(rng):                                                                              # C
    s = _series(rng)
    area = rng.choice(sorted(s.area.unique()))
    sa = s[s.area == area]
    y1, y2 = sorted(rng.sample(sorted(sa.year.unique()), 2))
    a, b = sa[sa.year == y1].iloc[0], sa[sa.year == y2].iloc[0]
    true = pct_change(a.num, b.num)
    if abs(true) < 1:
        raise ValueError("too small")
    what, unit = unit_of(a.measure)
    mode = rng.choice(["right", "wrong_size", "wrong_dir"])
    if mode == "right":
        claim, ok = true, True
    elif mode == "wrong_size":
        claim, ok = true * rng.choice([0.5, 1.5, 2.0]), False
    else:
        claim, ok = -true, False
    word = "rose" if claim > 0 else "fell"
    q = (f"A briefing note says the {what} for {area} {word} by {abs(r2(claim)):.2f}% between the years ending March "
         f"{y1} and {y2} in {a.file} (sheet {a.sheet}). Is that correct? State the actual percentage change.")
    tw = "rose" if true > 0 else "fell"
    ans = (("Yes. " if ok else "No. ") + f"The {what} for {area} {tw} by {abs(r2(true)):.2f}% (from {a.display} to {b.display}).")
    el = [Element("claim_correct", "bool", ok, claim=f"the note's claim ({word} by {abs(r2(claim)):.2f}%) is correct", anchors=[B._a(a), B._a(b)]),
          Element("actual_pct", "number", r2(true), "%", 0.005, anchors=[B._a(a), B._a(b)])]
    return q, ans, [B._ev(a), B._ev(b)], el, "trap", [a.src]


def bus_edge_year(rng):                                                                                # D
    s = _series(rng)
    first = int(s.year.min())
    area = rng.choice(sorted(s.area.unique()))
    what, unit = unit_of(s.measure.iloc[0])
    f, sh = s.file.iloc[0], s.sheet.iloc[0]
    present = rng.random() < 0.5
    y = first if present else first - rng.randint(1, 4)
    fr = s[(s.area == area) & (s.year == first)].iloc[0]
    q = f"What was the {what} for {area} in the year ending March {y}, according to {f} (sheet {sh})?"
    if present:
        ans = f"{area} had {fr.display} ({unit}) in the year ending March {y}."
        el = [Element("value", "number", fr.num, B.unit_alias(unit), B._tol(fr.display), anchors=[B._a(fr)])]
        if fr.marker:
            raise ValueError("marker")
    else:
        ans = f"The workbook cannot answer this: sheet {sh} starts in the year ending March {first}, so there is no figure for {y}."
        el = [Element("insufficient", "regex", [r"cannot|can't|not (available|included|covered|in the)|no (figure|data|value)|starts? in|begins?"],
                      anchors=[B._a(fr)]),
              Element("first_year", "number", first, None, 0, anchors=[B._a(fr)])]
    return q, ans, [B._ev(fr)], el, "lookup" if present else "trap", [fr.src]


def bus_sum_regions(rng):                                                                              # E
    s = _series(rng, regions_only=True)
    y = rng.choice(sorted(s.year.unique()))
    sy = s[(s.year == y) & s.area.isin(B.REGIONS) & s.num.notna()]
    if len(sy) < 3:
        raise ValueError("few")
    pick = sy.sample(3, random_state=rng.randint(0, 10**6))
    what, unit = unit_of(pick.measure.iloc[0])
    nd = max(_decimals(d) for d in pick.display)
    tot = float(pick.num.sum())
    names = ", ".join(pick.area.tolist()[:-1]) + " and " + pick.area.iloc[-1]
    q = (f"Using {pick.file.iloc[0]} (sheet {pick.sheet.iloc[0]}), what is the combined {what} of {names} in the year "
         f"ending March {y}? Give the total with its unit.")
    ans = f"The combined {what} is {tot:,.{nd}f} ({unit})."
    el = [Element("total", "number", round(tot, nd), B.unit_alias(unit), _num_tol(*pick.display), anchors=[B._a(r) for _, r in pick.iterrows()])]
    return q, ans, [B._ev(r) for _, r in pick.iterrows()], el, "calc", [pick.src.iloc[0]]


def bus_both_rose(rng):                                                                                # F
    s = _series(rng, regions_only=True)
    r1, r2_ = rng.sample(sorted(set(s.area) & set(B.REGIONS)), 2)
    y1, y2 = sorted(rng.sample(sorted(s.year.unique()), 2))
    rows = {}
    for r in (r1, r2_):
        sa = s[s.area == r]
        rows[r] = (sa[sa.year == y1].iloc[0], sa[sa.year == y2].iloc[0])
    ch = {r: pct_change(rows[r][0].num, rows[r][1].num) for r in rows}
    both = all(v > 0 for v in ch.values())
    what, _ = unit_of(rows[r1][0].measure)
    q = (f"Did the {what} rise in both {r1} and {r2_} between the years ending March {y1} and {y2} "
         f"({rows[r1][0].file}, sheet {rows[r1][0].sheet})? Give each percentage change.")
    ans = (("Yes" if both else "No") + f". {r1}: {r2(ch[r1]):.2f}%; {r2_}: {r2(ch[r2_]):.2f}%.")
    an = lambda r: [B._a(rows[r][0]), B._a(rows[r][1])]
    el = [Element("both_rose", "bool", both, claim=f"the {what} rose in both {r1} and {r2_}", anchors=an(r1) + an(r2_)),
          Element(f"{r1} pct", "number", r2(ch[r1]), "%", 0.005, anchors=an(r1)),
          Element(f"{r2_} pct", "number", r2(ch[r2_]), "%", 0.005, anchors=an(r2_))]
    ev = [B._ev(x) for r in rows for x in rows[r]]
    return q, ans, ev, el, "calc", [rows[r1][0].src]


# =============================================================================================== buildings & energy
def _ys(rng, k=2, lo=2000):
    return H._years(rng, k, lo)


def hsy_three_part(rng):                                                                               # A
    area = rng.choice(HSY_CITIES[:3] + ["PKS"])
    block, label = rng.choice([("fuel", "Yhteensä"), ("sector", "Asuminen"), ("sector", "Palvelut"), ("fuel", "Kaukolämpö")])
    y1, y2 = _ys(rng)
    a, b = H._row(area, block, label, y1), H._row(area, block, label, y2)
    d, p = b.stored - a.stored, pct_change(a.stored, b.stored)
    name = "the metropolitan area (PKS)" if area == "PKS" else area
    q = (f"For {a.label_en} energy consumption in {name}, what were the values in {y1} and {y2} in GWh, what was the "
         f"change in GWh, and what was the percentage change? Use the HSY workbook.")
    ans = f"{y1}: {H._f(a.stored)} GWh; {y2}: {H._f(b.stored)} GWh; change {H._f(d)} GWh ({H._f(p)}%)."
    an = [H._a(a), H._a(b)]
    el = [Element(f"{y1} value", "number", r2(a.stored), "GWh", 0.005, anchors=[H._a(a)]),
          Element(f"{y2} value", "number", r2(b.stored), "GWh", 0.005, anchors=[H._a(b)]),
          Element("change_gwh", "number", r2(d), "GWh", 0.005, anchors=an),
          Element("change_pct", "number", r2(p), "%", 0.005, anchors=an)]
    return q, ans, [H._ev(a), H._ev(b)], el, "calc", [a.src]


def hsy_rank_share(rng):                                                                               # B
    sector = rng.choice(["Asuminen", "Palvelut", "Teollisuus"])
    y = rng.choice(_ys(rng, 3))
    vals = {}
    for c in HSY_CITIES:
        p, t = H._row(c, "sector", sector, y), H._row(c, "sector", "Yhteensä", y)
        vals[c] = (p, t, p.stored / t.stored * 100)
    hi, lo = max(vals, key=lambda k: vals[k][2]), min(vals, key=lambda k: vals[k][2])
    label = vals[hi][0].label_en
    q = (f"Of Helsinki, Espoo, Vantaa and Kauniainen, which had the highest share of its total energy use from the "
         f"{label} sector in {y}, and which the lowest? Give both shares.")
    ans = f"Highest: {hi}, {H._f(vals[hi][2])}%. Lowest: {lo}, {H._f(vals[lo][2])}%."
    an = lambda c: [H._a(vals[c][0]), H._a(vals[c][1])]
    el = [Element("highest city", "text", hi, aliases=[hi], anchors=an(hi)),
          Element("highest share", "number", r2(vals[hi][2]), "%", 0.005, anchors=an(hi)),
          Element("lowest city", "text", lo, aliases=[lo], anchors=an(lo)),
          Element("lowest share", "number", r2(vals[lo][2]), "%", 0.005, anchors=an(lo))]
    return q, ans, [H._ev(x) for c in (hi, lo) for x in vals[c][:2]], el, "calc", [vals[hi][0].src]


def hsy_false_claim(rng):                                                                              # C
    area = rng.choice(HSY_CITIES[:3])
    y = rng.choice(_ys(rng, 3))
    r = H._row(area, "fuel", "Yhteensä", y)
    mode = rng.choice(["right", "wrong", "wrong"])
    claim = r.stored if mode == "right" else r.stored * rng.choice([0.85, 0.92, 1.1, 1.2])
    ok = mode == "right"
    q = (f"A report states that {area}'s total energy consumption in {y} was {r2(claim):,.2f} GWh. Is that consistent "
         f"with the HSY workbook? Give the workbook's figure to two decimals.")
    ans = (("Yes. " if ok else "No. ") + f"The workbook's stored value for {area} in {y} is {H._f(r.stored)} GWh.")
    el = [Element("consistent", "bool", ok, claim="the report's figure is consistent with the workbook", anchors=[H._a(r)]),
          Element("workbook value", "number", r2(r.stored), "GWh", 0.005, anchors=[H._a(r)])]
    return q, ans, [H._ev(r)], el, "trap", [r.src]


def hsy_edge_year(rng):                                                                                # D
    area = rng.choice(HSY_CITIES[:3])
    present = rng.random() < 0.5
    y = rng.choice([1990, 2000]) if present else rng.choice([1991, 1993, 1995, 1997, 1999])
    r1990, r2000 = H._row(area, "fuel", "Yhteensä", 1990), H._row(area, "fuel", "Yhteensä", 2000)
    q = f"What was {area}'s total energy consumption in {y}, according to the HSY workbook?"
    if present:
        r = r1990 if y == 1990 else r2000
        ans = f"{area}'s total energy consumption in {y} was {H._f(r.stored)} GWh."
        el = [Element("value", "number", r2(r.stored), "GWh", 0.005, anchors=[H._a(r)])]
        ev = [H._ev(r)]
    else:
        ans = (f"The workbook cannot give this: it covers 1990 and then 2000–2024, so there is no {y} value.")
        el = [Element("insufficient", "regex", [r"cannot|can't|not (available|included|covered)|no .{0,20}value|does not (contain|include|cover)",
                                                  r"1990 and (then )?2000"], anchors=[anchor(r1990.src, r1990.file, "B2")])]
        ev = [f"{r1990.src} | {r1990.file}, sheet Tulokset, cells B2:C2 | years 1990, 2000"]
    return q, ans, ev, el, "lookup" if present else "trap", [r1990.src]


def hsy_long_sum(rng):                                                                                 # E
    y = rng.choice(_ys(rng, 3))
    parts = [H._row(c, "fuel", "Yhteensä", y) for c in HSY_CITIES[:3]]
    tot = sum(p.stored for p in parts)
    q = (f"What was the combined total energy consumption of Helsinki, Espoo and Vantaa in {y}, in GWh to two decimals? "
         f"Use the HSY workbook.")
    ans = f"The combined total was {H._f(tot)} GWh ({', '.join(H._f(p.stored) for p in parts)})."
    el = [Element("total_gwh", "number", r2(tot), "GWh", 0.005, anchors=[H._a(p) for p in parts])]
    return q, ans, [H._ev(p) for p in parts], el, "calc", [parts[0].src]


def hsy_both_rose(rng):                                                                                # F
    c1, c2 = rng.sample(HSY_CITIES[:3], 2)
    y1, y2 = _ys(rng)
    rows = {c: (H._row(c, "fuel", "Yhteensä", y1), H._row(c, "fuel", "Yhteensä", y2)) for c in (c1, c2)}
    ch = {c: rows[c][1].stored - rows[c][0].stored for c in rows}
    both = all(v > 0 for v in ch.values())
    q = (f"Did total energy consumption rise in both {c1} and {c2} between {y1} and {y2}? Give each change in GWh "
         f"(HSY workbook, stored values).")
    ans = (("Yes" if both else "No") + f". {c1}: {H._f(ch[c1])} GWh; {c2}: {H._f(ch[c2])} GWh.")
    an = lambda c: [H._a(rows[c][0]), H._a(rows[c][1])]
    el = [Element("both_rose", "bool", both, claim=f"total energy consumption rose in both {c1} and {c2}", anchors=an(c1) + an(c2)),
          Element(f"{c1} change", "number", r2(ch[c1]), "GWh", 0.005, anchors=an(c1)),
          Element(f"{c2} change", "number", r2(ch[c2]), "GWh", 0.005, anchors=an(c2))]
    return q, ans, [H._ev(x) for c in rows for x in rows[c]], el, "calc", [rows[c1][0].src]


# =============================================================================================== urban greenery
def _S(p):
    return find_source(PACK_TPO, p)


def tpo_two_zones(rng):                                                                                # A
    src = _S(r"^zones-")
    z = spatial.load(src)
    z = z[z["_valid"]]
    two = z.sample(2, random_state=rng.randint(0, 10**6))
    refs = list(two.reference)
    ar = [spatial.area(src, crs=27700, unit="ha", key="reference", reference=r_) for r_ in refs]
    v = [r2(a.value, 2) for a in ar]
    if v[0] == v[1]:
        raise ValueError("tie")
    big = refs[0] if v[0] > v[1] else refs[1]
    q = (f"From the published geometry in {src_file(src)}, calculated in British National Grid metres, what are the "
         f"areas of zones {refs[0]} and {refs[1]} in hectares (two decimals)? Which is larger, and by how many hectares?")
    ans = (f"{refs[0]}: {v[0]:.2f} ha; {refs[1]}: {v[1]:.2f} ha. {big} is larger, by {abs(r2(ar[0].value - ar[1].value, 2)):.2f} ha.")
    an = lambda r_: [anchor(src, src_file(src), r_)]
    el = [Element(f"{refs[0]} area", "number", v[0], "ha", 0.005, anchors=an(refs[0])),
          Element(f"{refs[1]} area", "number", v[1], "ha", 0.005, anchors=an(refs[1])),
          Element("larger", "text", big, aliases=[big], anchors=an(big)),
          Element("difference", "number", r2(abs(ar[0].value - ar[1].value), 2), "ha", 0.01, anchors=an(refs[0]) + an(refs[1]))]
    ev = [e for a in ar for e in a.evidence_lines()]
    return q, ans, ev, el, "spatial", [src], T.CONTEXT_GEOM


def tpo_order_counts(rng):                                                                             # B
    src = _S(r"^trees-2026")
    g = spatial.load(src)
    vc = g["tree-preservation-order"].value_counts()
    cand = sorted(vc[vc >= 2].index)
    pick = rng.sample(cand, 3)
    cnt = {o: int(vc[o]) for o in pick}
    if len(set(cnt.values())) < 3:
        raise ValueError("ties")
    hi, lo = max(cnt, key=cnt.get), min(cnt, key=cnt.get)
    q = (f"In {src_file(src)}, which of orders {pick[0]}, {pick[1]} and {pick[2]} has the most tree points and which the "
         f"fewest? Give both counts.")
    ans = f"Most: {hi} with {cnt[hi]} tree points. Fewest: {lo} with {cnt[lo]}."
    an = lambda o: [anchor(src, src_file(src), o)]
    el = [Element("most order", "text", hi, aliases=[hi], anchors=an(hi)),
          Element("most count", "number", cnt[hi], "tree", 0, anchors=an(hi)),
          Element("fewest order", "text", lo, aliases=[lo], anchors=an(lo)),
          Element("fewest count", "number", cnt[lo], "tree", 0, anchors=an(lo))]
    ev = [f"{src} | {src_file(src)}, tree-preservation-order={o} | {cnt[o]} features" for o in (hi, lo)]
    return q, ans, ev, el, "lookup", [src], T.CONTEXT


def tpo_false_count(rng):                                                                              # C
    src = _S(r"^trees-2026")
    g = spatial.load(src)
    vc = g["tree-preservation-order"].value_counts()
    order = rng.choice(sorted(vc[vc >= 3].index))
    n = int(vc[order])
    ok = rng.random() < 0.35
    claim = n if ok else n + rng.choice([-2, -1, 1, 2, 5])
    q = (f"A note says {src_file(src)} lists {claim} tree points for order {order}. Is that right? Give the actual count.")
    ans = (("Yes. " if ok else "No. ") + f"{src_file(src)} lists {n} tree points for {order}.")
    an = [anchor(src, src_file(src), order)]
    el = [Element("claim_correct", "bool", ok, claim=f"the note's count ({claim}) is right", anchors=an),
          Element("actual", "number", n, "tree", 0, anchors=an)]
    return q, ans, [f"{src} | {src_file(src)}, tree-preservation-order={order} | {n} features"], el, "trap", [src], T.CONTEXT


def tpo_date_pair(rng):                                                                                # D
    src = _S(r"^trees-dataset")
    t = tables.table(src)
    t = t[t.reference.str.strip() != ""]
    present = rng.random() < 0.5
    sub = t[(t.made_date.str.strip() != "") & ((t.confirmed_date.str.strip() != "") if present else (t.confirmed_date.str.strip() == ""))]
    r = sub.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    q = (f"How many calendar days passed between the made date and the confirmed date of {r.reference} in {src_file(src)} "
         f"(excluding the starting day)? If a date is missing, say so rather than estimating.")
    an = [anchor(src, src_file(src), r.reference)]
    ev = [f"{src} | {src_file(src)}, line {r['_line']}, reference={r.reference} | made_date and confirmed_date"]
    if present:
        n = days_between(r.made_date, r.confirmed_date)
        ans = (f"{r.reference} was made on {T._long_date(r.made_date)} and confirmed on {T._long_date(r.confirmed_date)}: {n} days.")
        el = [Element("days", "number", n, "days", 0, anchors=an)]
    else:
        ans = (f"It cannot be calculated: {r.reference} has a made date ({T._long_date(r.made_date)}) but its confirmed_date is blank.")
        el = [Element("insufficient", "regex", [r"cannot|can't|not (possible|recorded)|no confirm|unable", r"blank|missing|empty|not recorded|null"], anchors=an)]
    return q, ans, ev, el, "date" if present else "trap", [src], T.CONTEXT


# template id -> (fn, domain, pack, default context, failure type, half, weight)
TEMPLATES = {
    "fail.bus_two_places": (bus_two_places, "transport", PACK_BUS, B.CONTEXT, "A_omitted", "dev", 9),
    "fail.bus_false_claim": (bus_false_claim, "transport", PACK_BUS, B.CONTEXT, "C_premise", "dev", 9),
    "fail.bus_sum_regions": (bus_sum_regions, "transport", PACK_BUS, B.CONTEXT, "E_digits", "dev", 8),
    "fail.hsy_rank_share": (hsy_rank_share, "buildings_energy", PACK_HSY, H.CONTEXT, "B_wrongline", "dev", 8),
    "fail.hsy_edge_year": (hsy_edge_year, "buildings_energy", PACK_HSY, H.CONTEXT, "D_decline", "dev", 8),
    "fail.hsy_both_rose": (hsy_both_rose, "buildings_energy", PACK_HSY, H.CONTEXT, "F_verdict", "dev", 8),
    "fail.tpo_two_zones": (tpo_two_zones, "urban_greenery", PACK_TPO, T.CONTEXT, "A_omitted", "dev", 7),
    "fail.tpo_false_count": (tpo_false_count, "urban_greenery", PACK_TPO, T.CONTEXT, "C_premise", "dev", 8),
    "fail.bus_rank_gap": (bus_rank_gap, "transport", PACK_BUS, B.CONTEXT, "B_wrongline", "held", 9),
    "fail.bus_edge_year": (bus_edge_year, "transport", PACK_BUS, B.CONTEXT, "D_decline", "held", 9),
    "fail.bus_both_rose": (bus_both_rose, "transport", PACK_BUS, B.CONTEXT, "F_verdict", "held", 8),
    "fail.hsy_three_part": (hsy_three_part, "buildings_energy", PACK_HSY, H.CONTEXT, "A_omitted", "held", 9),
    "fail.hsy_false_claim": (hsy_false_claim, "buildings_energy", PACK_HSY, H.CONTEXT, "C_premise", "held", 8),
    "fail.hsy_long_sum": (hsy_long_sum, "buildings_energy", PACK_HSY, H.CONTEXT, "E_digits", "held", 8),
    "fail.tpo_order_counts": (tpo_order_counts, "urban_greenery", PACK_TPO, T.CONTEXT, "B_wrongline", "held", 8),
    "fail.tpo_date_pair": (tpo_date_pair, "urban_greenery", PACK_TPO, T.CONTEXT, "D_decline", "held", 8),
}
