"""Transport generators — DfT bus statistics workbooks (Train family dft-bus-2026).

Convention (pack guide + Train Context): use numbers as visibly formatted; keep intermediates unrounded;
percentages and percentage points to two decimals. Miles and kilometre workbooks are alternative representations.
"""
from __future__ import annotations

import random
import re

import pandas as pd

from citytools import cells
from citytools.core import pct_change, round_half_up as r2, share

from .schema import Element, anchor
from .structures import PACK_BUS, bus_catalogue, bus_src, unit_of

CONTEXT = ("Use the numbers as they are visibly formatted in the supplied workbooks, rather than extra decimal places "
           "stored inside their cells. Keep intermediate calculations unrounded. Report percentages and percentage-point "
           "changes to two decimal places unless the question specifies otherwise.")
REGIONS = ["North East", "North West", "Yorkshire and the Humber", "East Midlands", "West Midlands", "East of England",
           "London", "South East", "South West"]


def _a(row):
    return anchor(row["src"], row["file"], row["cell"])


def _ev(row, claim=""):
    return f"{row['src']} | {row['file']}, sheet {row['sheet']}, cell {row['cell']} | {claim or row['display']}"


def _fmt(x, nd=2):
    return f"{r2(x, nd):,.{nd}f}"          # HALF_UP, identical to the element value


def _numeric(df):
    return df[df.num.notna() & df.marker.isna()]


GEOS = set(REGIONS) | {"England", "Scotland", "Wales", "Great Britain", "England outside London",
                       "English metropolitan areas", "English non-metropolitan areas"}


def _pick_series(rng, min_years=2, regions_only=False, all_regions=False):
    cat = _numeric(bus_catalogue())
    keys = cat.groupby(["src", "sheet"]).size()
    keys = keys[keys > 20].index.tolist()
    rng.shuffle(keys)
    for src, sheet in keys:
        s = cat[(cat.src == src) & (cat.sheet == sheet)]
        meas = s.measure.iloc[0]
        if not re.search(r"\([^)]+\)", meas) or re.search(r"described|column", meas, re.I):
            continue                                    # needs a real 'Measure (unit)' row
        s = s[s.area.isin(GEOS)]                         # geographic columns only
        region_count = s.loc[s.area.isin(REGIONS), "area"].nunique()
        if s.area.nunique() < 3 or (regions_only and region_count < (len(REGIONS) if all_regions else 5)):
            continue
        if "per cent" in s.measure.iloc[0].lower() or "percentage" in s.measure.iloc[0].lower() or "index" in s.measure.iloc[0].lower():
            continue
        if s.year.nunique() >= min_years:
            return s
    raise RuntimeError("no series")


def lookup_value(rng):
    s = _pick_series(rng)
    all_cells = bus_catalogue()
    all_cells = all_cells[(all_cells.src == s.src.iloc[0]) & (all_cells.sheet == s.sheet.iloc[0])]
    repeated = all_cells.duplicated(["area", "year"], keep=False)
    ambiguous = set(zip(all_cells.loc[repeated, "area"], all_cells.loc[repeated, "year"]))
    s = s[[pair not in ambiguous for pair in zip(s.area, s.year)]]
    if s.empty:
        raise ValueError("no unambiguous area/year cells in sheet")
    r = s.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    what, unit = unit_of(r.measure)
    q = (f"From {r.file}, sheet {r.sheet}, what was the {what} for {r.area} in the year ending March {r.year}? "
         f"Give the figure as shown in the workbook, with its unit.")
    ans = f"For {r.area} in the year ending March {r.year}, {r.file} shows {r.display}" + (f" ({what}, {unit})." if unit else f" ({what}).")
    el = [Element("value", "number", r.num, unit_alias(unit), tol=_tol(r.display), anchors=[_a(r)])]
    return q, ans, [_ev(r)], el, "lookup", [r.src]


def pct_change_years(rng):
    s = _pick_series(rng)
    frame = cells._cells(s.src.iloc[0])
    frame = frame[frame.sheet == s.sheet.iloc[0]]
    head = frame[(frame.col == 1) & frame.display.astype(str).str.strip().str.fullmatch("Year ending March", case=False)]
    if len(head) != 1:
        raise LookupError("ambiguous year header")
    headers = frame[frame.row == head.iloc[0].row]
    types = headers[headers.display.astype(str).str.strip().str.fullmatch("Service type", case=False)]
    if len(types) > 1:
        raise LookupError("ambiguous service type column")
    if len(types) == 1:
        col = int(types.iloc[0].col)
        total_rows = frame[(frame.col == col) & frame.display.astype(str).str.strip().str.fullmatch("Total", case=False)].row
        s = s[s.cell.astype(str).str.extract(r"(\d+)$")[0].astype(int).isin(set(total_rows))]
    if s.empty:
        raise LookupError("no Total service series")
    area = rng.choice(sorted(s.area.unique()))
    sa = s[s.area == area]
    sa = sa[~sa.duplicated("year", keep=False)]
    if sa.year.nunique() < 2:
        raise LookupError("fewer than two unambiguous years")
    y1, y2 = sorted(rng.sample(sorted(sa.year.unique()), 2))
    a, b = sa[sa.year == y1].iloc[0], sa[sa.year == y2].iloc[0]
    what, unit = unit_of(a.measure)
    ch = pct_change(a.num, b.num)
    q = (f"Using {a.file} (sheet {a.sheet}), by what percentage did the {what} for {area} change between the years "
         f"ending March {y1} and {y2}? Did it rise or fall?")
    direction = "rose" if ch > 0 else "fell" if ch < 0 else "did not change"
    ans = (f"It {direction} by {_fmt(abs(ch))}% — from {a.display} in {y1} to {b.display} in {y2} ({unit}), "
           f"a change of {_fmt(ch)}%.")
    el = [Element("pct_change", "number", r2(ch), "%", 0.005, anchors=[_a(a), _a(b)]),
          Element("direction", "text", direction, aliases=[{"rose": "increase", "fell": "decrease"}.get(direction, direction),
                                                          {"rose": "rose", "fell": "fell"}.get(direction, direction),
                                                          {"rose": "grew", "fell": "declined"}.get(direction, direction)],
                  anchors=[_a(a), _a(b)]),
          Element("source_units", "source_unit_consistency", {"values": [float(a.num), float(b.num)], "unit": unit},
                  anchors=[_a(a), _a(b)])]
    return q, ans, [_ev(a), _ev(b)], el, "calc", [a.src]


def share_of_base(rng):
    s = _pick_series(rng, regions_only=True)
    years = sorted(s.year.unique())
    y1, y2 = years[0] + rng.randint(5, 12), years[-1]
    if y1 not in years:
        y1 = years[len(years) // 2]
    r1, r2_ = rng.sample(sorted(set(s.area) & set(REGIONS)), 2)
    vals = {}
    for ar in (r1, r2_):
        sa = s[s.area == ar]
        a, b = sa[sa.year == y1].iloc[0], sa[sa.year == y2].iloc[0]
        vals[ar] = (a, b, share(b.num, a.num))
    closer = max(vals, key=lambda k: vals[k][2])
    what, _ = unit_of(s.measure.iloc[0])
    q = (f"For a planning note, which is closer to its year-ending-March {y1} level of {what}: {r1} or {r2_}? "
         f"Express {y2} as a percentage of {y1} for each, using {s.file.iloc[0]}.")
    ans = (f"{r1} reached {_fmt(vals[r1][2])}% of its {y1} level in {y2}; {r2_} reached {_fmt(vals[r2_][2])}%. "
           f"{closer} is closer to its {y1} level.")
    ev = [_ev(vals[r1][0]), _ev(vals[r1][1]), _ev(vals[r2_][0]), _ev(vals[r2_][1])]
    el = [Element(f"{r1} pct", "number", r2(vals[r1][2]), "%", 0.005, anchors=[_a(vals[r1][0]), _a(vals[r1][1])]),
          Element(f"{r2_} pct", "number", r2(vals[r2_][2]), "%", 0.005, anchors=[_a(vals[r2_][0]), _a(vals[r2_][1])]),
          Element("closer", "text", closer, aliases=[closer], anchors=[_a(vals[closer][0]), _a(vals[closer][1])])]
    return q, ans, ev, el, "calc", [s.src.iloc[0]]


def rank_regions(rng):
    s = _pick_series(rng, regions_only=True, all_regions=True)
    y = rng.choice(sorted(s.year.unique()))
    sy = s[(s.year == y) & s.area.isin(REGIONS)]
    hi = rng.random() < 0.5
    r = sy.loc[sy.num.idxmax() if hi else sy.num.idxmin()]
    what, unit = unit_of(r.measure)
    word = "highest" if hi else "lowest"
    q = (f"Among the nine English regions in {r.file} (sheet {r.sheet}), which had the {word} {what} in the year "
         f"ending March {y}, and what was the figure?")
    ans = f"{r.area} had the {word} figure: {r.display}" + (f" ({unit})." if unit else ".")
    el = [Element("region", "text", r.area, aliases=[r.area], anchors=[_a(r)]),
          Element("value", "number", r.num, unit_alias(unit), _tol(r.display), anchors=[_a(r)])]
    return q, ans, [_ev(r, f"{r.area} {r.display}")] + [_ev(x) for _, x in sy.drop(index=r.name).head(2).iterrows()], el, "lookup", [r.src]


def marker_trap(rng):
    cat = bus_catalogue()
    m = cat[cat.marker.fillna("").str.contains(r"\[z\]|\[x\]", regex=True)]
    r = m.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    code = "[z]" if "[z]" in r.marker else "[x]"
    meaning = {"[z]": "not applicable", "[x]": "not available"}[code]
    legend = cells.find(r.src, r"shorthand", sheet=r.sheet)
    leg_cell = legend.cell.iloc[0] if len(legend) else "A3"
    what, _ = unit_of(r.measure)
    q = (f"A colleague's chart shows a zero for {r.area} in the year ending March {r.year} for {what} ({r.file}, sheet "
         f"{r.sheet}). The workbook cell reads {r.display}. Can that be plotted as zero?")
    ans = (f"No. The cell shows {code}, which the workbook defines as {meaning} — it is not a measured zero, so no value "
           f"should be plotted for {r.area} in {r.year}.")
    ev = [_ev(r, f"{code}"), f"{r.src} | {r.file}, sheet {r.sheet}, cell {leg_cell} | {code} = {meaning}"]
    el = [Element("can_plot_zero", "bool", False, claim="the cell can be plotted as zero", anchors=[_a(r)]),
          Element("meaning", "text", meaning, aliases=[meaning], anchors=[anchor(r.src, r.file, leg_cell)])]
    return q, ans, ev, el, "trap", [r.src]


def miles_km_trap(rng):
    cat = _numeric(bus_catalogue())
    km = cat[cat.file == "bus02_km.ods"]
    mi = cat[cat.file == "bus02_mi.ods"]
    sheet_km = rng.choice(sorted(km.sheet.unique()))
    sheet_mi = sheet_km.replace("_km", "_mi")
    k = km[km.sheet == sheet_km]
    mm = mi[mi.sheet == sheet_mi]
    def totals_or_unique(series):
        source, sheet = series.src.iloc[0], series.sheet.iloc[0]
        frame = cells._cells(source)
        frame = frame[frame.sheet == sheet]
        has_types = frame[(frame.col == 2) & (frame.display.astype(str).str.strip().str.lower() == "service type")]
        if not has_types.empty:
            total_rows = set(frame[(frame.col == 2) & (frame.display.astype(str).str.strip().str.lower() == "total")].row)
            series = series[series.cell.str.extract(r"(\d+)$", expand=False).astype(int).isin(total_rows)]
        return series[~series.duplicated(["area", "year"], keep=False)]

    k, mm = totals_or_unique(k), totals_or_unique(mm)
    j = k.merge(mm, on=["area", "year"], suffixes=("_k", "_m"))
    if j.empty:
        raise ValueError("no uniquely matched total mileage and kilometre cells")
    r = j.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    q = (f"To get total bus distance for {r.area} in the year ending March {r.year}, someone added the vehicle miles "
         f"({r.file_m}, sheet {r.sheet_m}) to the vehicle kilometres ({r.file_k}, sheet {r.sheet_k}). "
         "Is that valid, and what is the kilometre figure?")
    ans = (f"No. The miles and kilometre workbooks are alternative representations of the same distance, not additional "
           f"activity, so they must not be added. The kilometre figure is {r.display_k} (millions of vehicle kilometres).")
    a_k = anchor(r.src_k, r.file_k, r.cell_k)
    ev = [f"{r.src_k} | {r.file_k}, sheet {r.sheet_k}, cell {r.cell_k} | {r.display_k}",
          f"{r.src_m} | {r.file_m}, sheet {r.sheet_m}, cell {r.cell_m} | {r.display_m}"]
    el = [Element("valid_to_add", "bool", False, claim="miles and kilometres can be added", anchors=[a_k, anchor(r.src_m, r.file_m, r.cell_m)]),
          Element("km", "number", r.num_k, "million vehicle kilometres", _tol(r.display_k), anchors=[a_k])]
    return q, ans, ev, el, "trap", [r.src_k, r.src_m]


def km_per_journey(rng):
    cat = _numeric(bus_catalogue())
    pkm = cat[(cat.file == "bus03.ods") & (cat.sheet == "BUS03a_km")]
    jr = cat[(cat.file == "bus01.ods") & (cat.sheet == "BUS01a")]
    j = pkm.merge(jr, on=["area", "year"], suffixes=("_p", "_j"))
    r = j.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
    v = r.num_p * 1e9 / (r.num_j * 1e6)
    q = (f"Estimate the average distance per bus passenger journey for {r.area} in the year ending March {r.year}, from "
         f"the displayed passenger-kilometre total (bus03.ods) and passenger-journey total (bus01.ods).")
    ans = (f"About {_fmt(v)} km per journey: {r.display_p} billion passenger kilometres divided by {r.display_j} million "
           f"passenger journeys.")
    ev = [f"{r.src_p} | bus03.ods, sheet BUS03a_km, cell {r.cell_p} | {r.display_p} billion passenger km",
          f"{r.src_j} | bus01.ods, sheet BUS01a, cell {r.cell_j} | {r.display_j} million journeys"]
    el = [Element("km_per_journey", "number", r2(v), "km", 0.005,
                  anchors=[anchor(r.src_p, "bus03.ods", r.cell_p), anchor(r.src_j, "bus01.ods", r.cell_j)])]
    return q, ans, ev, el, "calc", [r.src_p, r.src_j]


def missing_year(rng):
    s = _pick_series(rng)
    first = int(s.year.min())
    y = first - rng.randint(1, 4)
    area = rng.choice(sorted(s.area.unique()))
    what, _ = unit_of(s.measure.iloc[0])
    f, sh = s.file.iloc[0], s.sheet.iloc[0]
    first_row = s[(s.area == area) & (s.year == first)].iloc[0]
    frame = cells._cells(first_row.src)
    labels = frame[(frame.sheet == sh) & (frame.col == 1)].copy()
    labels = labels[labels.display.astype(str).str.strip().str.fullmatch(r"(?:19|20)\d{2}")]
    labels = labels.sort_values("row")
    if (labels.empty or int(str(labels.iloc[0].display).strip()) != first
            or min(int(str(value).strip()) for value in labels.display) != first):
        raise LookupError("first numeric series year does not match the first published year label")
    first_label, last_label = labels.iloc[0], labels.iloc[-1]
    year_anchor = anchor(first_row.src, f, first_label.cell, sheet=sh)
    q = f"What was the {what} for {area} in the year ending March {y}, according to {f} (sheet {sh})?"
    ans = (f"The workbook cannot answer this: sheet {sh} starts in the year ending March {first}, so there is no "
           f"figure for {y}.")
    el = [Element("insufficient", "regex", [r"cannot|can't|not (available|included|covered|in the)|no (figure|data|value)|starts? in|begins?",
                                              r"insufficient|does not (contain|include|cover)"], anchors=[year_anchor]),
          Element("first_year", "number", first, None, 0, anchors=[year_anchor])]
    ev = [f"{first_row.src} | {f}, sheet {sh}, cells {first_label.cell}:{last_label.cell} | published year labels",
          f"{first_row.src} | {f}, sheet {sh}, cell {first_label.cell} | first year shown: {first}"]
    return q, ans, ev, el, "trap", [first_row.src]


def unit_alias(unit: str):
    u = unit.lower()
    return {"millions": "million", "billions": "billion", "number": None, "percentage": "%", "£ millions": "£ million"}.get(u, u or None)


def _tol(display: str) -> float:
    d = str(display).replace(",", "")
    return 0.5 * 10 ** -(len(d.split(".")[1]) if "." in d else 0)


TEMPLATES = {"bus.lookup_value": (lookup_value, 9), "bus.pct_change": (pct_change_years, 10),
             "bus.share_of_base": (share_of_base, 8), "bus.rank_regions": (rank_regions, 7),
             "bus.marker_trap": (marker_trap, 13), "bus.miles_km_trap": (miles_km_trap, 11),
             "bus.km_per_journey": (km_per_journey, 8), "bus.missing_year": (missing_year, 10)}
DOMAIN, PACK, CONTEXTS = "transport", PACK_BUS, {"default": CONTEXT}
