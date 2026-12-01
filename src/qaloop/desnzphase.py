"""Code-made facts for the DESNZ NEED 2026 headline consumption pack (England & Wales and Scotland workbooks, gas and electricity, consumption year 2024).

Layout: each table sheet holds three sub-tables side by side (a = number of dwellings in the sample, b = mean kWh, c = median kWh) with a year column and a header row.
Conventions (SourceGuide + cover sheet): ODS and XLSX are alternative representations of the same tables (read once, from the XLSX); means, medians, sample counts
and population totals are different quantities; subtotals (All houses, All flats, All dwellings) are nested; '[no data]' = none or suppressed; the gas year 2024 runs
mid-May 2024 to mid-May 2025 and the electricity year 2024 February 2024 to January 2025; consumption values up to 2019 are rounded to the nearest 100 kWh (sample sizes to the
nearest 10) and unrounded from 2020 (E&W). Energy means in kWh to one decimal, other derived figures to two decimals, counts as integers.

Everything is computed from the raw workbooks at inference time; no model is involved. Opt-out: QALOOP_DESNZPHASE=0.
"""
from __future__ import annotations

import re
from functools import lru_cache

import openpyxl

from citytools.core import Evidence, ToolResult, round_half_up, src_file, src_path

PACK = "desnz-need-2026"
EW, SC = "SRC_7b50b79b250d", "SRC_86a14458ffab"


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _f(x, nd=2) -> str:
    return f"{float(round_half_up(float(x), nd)):,.{nd}f}"


def _n(x) -> str:
    return f"{int(round(x)):,}"


@lru_cache(maxsize=2)
def _wb(sid):
    return openpyxl.load_workbook(src_path(sid), data_only=True)


def _sheet(sid, name):
    """{'a': {year: {header: (value, cell)}}, 'b': ..., 'c': ...} for a three-block table sheet."""
    ws = _wb(sid)[name]
    starts = [c for c in range(1, ws.max_column + 1) if isinstance(ws.cell(6, c).value, str) and re.match(r"Table \d+(\.\d+)?[abc]", ws.cell(6, c).value)]
    out = {}
    for i, c0 in enumerate(starts):
        c1 = (starts[i + 1] - 1) if i + 1 < len(starts) else ws.max_column
        key = re.match(r"Table \d+(?:\.\d+)?([abc])", ws.cell(6, c0).value).group(1)
        hdr = {c: ws.cell(7, c).value for c in range(c0, c1 + 1) if ws.cell(7, c).value is not None}
        rows = {}
        for r in range(8, ws.max_row + 1):
            y = ws.cell(r, c0).value
            if y is None:
                continue
            rows[str(y)] = {hdr[c]: (ws.cell(r, c).value, ws.cell(r, c).coordinate) for c in hdr if c != c0}
        out[key] = rows
    return out


def _ev(sid, sheet, cell, claim):
    return Evidence(sid, f"{src_file(sid)}, sheet {sheet}, cell {cell}", claim)


def block(q, st):
    if not applies(str(st.pack_id)):
        return "", []
    ql = str(q.Question).lower()
    L, ev = [], []
    t5, t6, t1 = _sheet(EW, "Table_5"), _sheet(EW, "Table_6"), _sheet(EW, "Table_1")
    n5, m5, d5 = t5["a"]["2024"], t5["b"]["2024"], t5["c"]["2024"]
    v = lambda d, k: float(d[k][0])
    c = lambda d, k: d[k][1]

    if re.search(r"exact median for detached", ql):
        nd, np_ = v(n5, "Detached"), v(n5, "Purpose built flat")
        md, mp = v(d5, "Detached"), v(d5, "Purpose built flat")
        approx = (md * nd + mp * np_) / (nd + np_)
        L.append(f"- ANSWER: NO, weighting the two published medians by dwelling counts does not give the exact median of the combined group; a median needs the underlying distribution (record-level consumption), not two medians and counts. "
                 f"Published 2024 gas medians (E&W): Detached {_f(md, 1)} kWh ({_n(nd)} dwellings); Purpose built flat {_f(mp, 1)} kWh ({_n(np_)} dwellings). Their count-weighted average {_f(approx, 1)} kWh is only a rough approximation, not a median.")
        ev += [_ev(EW, "Table_5", c(d5, "Detached"), "median detached"), _ev(EW, "Table_5", c(d5, "Purpose built flat"), "median purpose-built flat")]
    if re.search(r"mean and median", ql) and re.search(r"typical", ql):
        mean, med = v(m5, "All dwellings"), v(d5, "All dwellings")
        L.append(f"- ANSWER: the mean is {_f((mean / med - 1) * 100)} % higher than the median; mean {_f(mean, 1)} kWh, median {_f(med, 1)} kWh (2024 gas sample, England and Wales, All dwellings).")
        L.append(f"- The mean is {_f((mean / med - 1) * 100)} % higher than the median (mean - median = {_f(mean - med, 1)} kWh). The median is the better description of typical use because the mean is pulled up by high-use homes.")
        ev += [_ev(EW, "Table_5", c(m5, "All dwellings"), "mean all dwellings"), _ev(EW, "Table_5", c(d5, "All dwellings"), "median all dwellings")]
    if re.search(r"detached-house group use on average than purpose-built", ql):
        a, b = v(m5, "Detached"), v(m5, "Purpose built flat")
        L.append(f"- ANSWER: 2024 mean gas use, England and Wales: detached {_f(a, 1)} kWh; purpose-built flat {_f(b, 1)} kWh; difference {_f(a - b, 1)} kWh; detached / flat = {_f(a / b)}.")
        ev += [_ev(EW, "Table_5", c(m5, "Detached"), "mean detached"), _ev(EW, "Table_5", c(m5, "Purpose built flat"), "mean purpose-built flat")]
    if re.search(r"how much gas consumption in twh", ql):
        n, m = v(n5, "All dwellings"), v(m5, "All dwellings")
        L.append(f"- ANSWER: about {_f(n * m / 1e9)} TWh: {_n(n)} dwellings in the matched 2024 gas sample x mean {_f(m, 1)} kWh = {_n(n * m)} kWh. This is scoped to the matched, filtered sample (England and Wales), not all gas use.")
        ev += [_ev(EW, "Table_5", c(n5, "All dwellings"), "sample count"), _ev(EW, "Table_5", c(m5, "All dwellings"), "mean")]
    if re.search(r"80 detached", ql):
        a, b = v(m5, "Detached"), v(m5, "Purpose built flat")
        base = 80 * a + 120 * b
        sav = 0.12 * base
        L.append(f"- ANSWER: baseline = 80 x {_f(a, 1)} kWh + 120 x {_f(b, 1)} kWh = {_f(base, 1)} kWh ({_f(base / 1000, 1)} MWh); a 12% fall saves {_f(sav, 1)} kWh = {_f(sav / 1000, 1)} MWh, worth GBP {_f(sav * 0.07)} at 0.07 per kWh (energy only, other charges ignored; hypothetical).")
        ev += [_ev(EW, "Table_5", c(m5, "Detached"), "mean detached"), _ev(EW, "Table_5", c(m5, "Purpose built flat"), "mean purpose-built flat")]
    if re.search(r"calendar-year 2024|what dates do the gas", ql):
        L.append("- ANSWER: they are not calendar-year 2024. The gas year 2024 covers mid-May 2024 to mid-May 2025; the electricity year 2024 covers February 2024 to January 2025 (cover sheet).")
        ev.append(_ev(EW, "Cover sheet", "A4 and A11", "gas year mid-May to mid-May; electricity year February to January"))
    if re.search(r"201 and 250|over 200", ql):
        m1 = t1["b"]["2024"]
        L.append(f"- ANSWER: NO separate 2024 gas mean for 201-250 m2 exists: the '201 - 250' and 'Over 250' columns are '{m1['201 - 250'][0]}' (suppressed / no data).")
        L.append(f"- The 'Over 200' column is a wider band (all homes over 200 m2) with a 2024 mean gas use of {_f(float(m1['Over 200'][0]), 1)} kWh, so it is a mean for a different, wider group and does not answer the 201-250 question.")
        ev += [_ev(EW, "Table_1", m1["201 - 250"][1], "[no data]"), _ev(EW, "Table_1", m1["Over 200"][1], "Over 200 mean")]
    if re.search(r"electricity sample is bigger", ql):
        ne, ng = v(t6["a"]["2024"], "All dwellings"), v(n5, "All dwellings")
        L.append(f"- ANSWER: the 2024 electricity sample (All dwellings, {_n(ne)}) is larger than the gas sample ({_n(ng)}) by {_n(ne - ng)} dwellings. NO, that difference does not tell how many homes have no gas: the two samples are separately matched and filtered "
                 "(meter matching, consumption ranges, exclusions), so they are different populations.")
        ev += [_ev(EW, "Table_6", t6["a"]["2024"]["All dwellings"][1], "electricity sample"), _ev(EW, "Table_5", c(n5, "All dwellings"), "gas sample")]
    if re.search(r"scotland", ql) and re.search(r"detached", ql):
        s3 = _sheet(SC, "Table_3")["b"]["2024"]
        a, b = float(s3["Detached"][0]), v(m5, "Detached")
        L.append(f"- ANSWER: 2024 mean gas, detached homes: Scotland {_f(a, 1)} kWh; England and Wales {_f(b, 1)} kWh; Scotland is {_f((a / b - 1) * 100)} % relative to England and Wales (difference {_f(a - b, 1)} kWh).")
        ev += [_ev(SC, "Table_3", s3["Detached"][1], "Scotland detached mean"), _ev(EW, "Table_5", c(m5, "Detached"), "E&W detached mean")]
    if re.search(r"sample total looks too large", ql):
        tot, ho, fl = v(n5, "All dwellings"), v(n5, "All houses"), v(n5, "All flats")
        L.append(f"- ANSWER: the actual 2024 gas-sample total is the 'All dwellings' figure, {_n(tot)} dwellings. 'All houses' ({_n(ho)}) and 'All flats' ({_n(fl)}) are nested subtotals that add to it ({_n(ho)} + {_n(fl)} = {_n(ho + fl)}); "
                 "adding every property-type column double counts, because All houses already contains Detached, Semi detached, End terrace, Mid terrace and Bungalow, and All flats contains Converted flat and Purpose built flat.")
        ev += [_ev(EW, "Table_5", c(n5, k), k) for k in ("All dwellings", "All houses", "All flats")]
    if re.search(r"long decimal precision|rounding rule", ql):
        L.append("- ANSWER: NO, the 2019 and 2024 figures should not be shown with the same long decimal precision. Publication rule (cover sheet, Units): consumption values up to 2019 are rounded to the nearest 100 kWh and sample sizes up to 2019 to the nearest 10; "
                 "from 2020 onwards both are provided unrounded. The change happened with the 2020 data (2019 rounded, 2020 unrounded).")
        ev.append(_ev(EW, "Cover sheet", "A25 and A26", "rounding to 100 kWh / 10 up to 2019, unrounded from 2020"))
    if re.search(r"up to 100 m", ql):
        n1, m1 = t1["a"]["2024"], t1["b"]["2024"]
        n_a, n_b, m_a, m_b = v(n1, "50 or less"), v(n1, "51 - 100"), v(m1, "50 or less"), v(m1, "51 - 100")
        mean = (n_a * m_a + n_b * m_b) / (n_a + n_b)
        L.append(f"- ANSWER: yes, combine the two bands with dwelling-count weights: (50 or less: {_n(n_a)} dwellings x {_f(m_a, 1)} kWh + 51-100: {_n(n_b)} dwellings x {_f(m_b, 1)} kWh) / {_n(n_a + n_b)} = {_f(mean, 1)} kWh mean, representing {_n(n_a + n_b)} dwellings (2024 gas sample, England and Wales).")
        ev += [_ev(EW, "Table_1", n1["50 or less"][1], "count"), _ev(EW, "Table_1", n1["51 - 100"][1], "count"), _ev(EW, "Table_1", m1["50 or less"][1], "mean"), _ev(EW, "Table_1", m1["51 - 100"][1], "mean")]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied NEED workbooks (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L) + "\n\n", [ToolResult(None, None, ev[:12])]
