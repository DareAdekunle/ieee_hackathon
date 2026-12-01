"""Independent checks of `qaloop.desnzphase` (evaluation only; never used to train or tune a model).

The facts come from the XLSX workbooks (openpyxl); the checks read the ODS copies of the same tables from the parsed cells table (pandas), locating columns by header text.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_desnzphase
"""
from __future__ import annotations

import re
import sys
import types

import pandas as pd

from citytools.core import processed

PACK = "buildings_energy__desnz-need-2026"
EW_ODS, SC_ODS = "SRC_ca354360133e", "SRC_c45cdb4bb8d8"


def _facts(question):
    from qaloop import desnzphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return desnzphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def _cells(sid):
    return pd.read_parquet(next(processed("cells").glob(f"{sid}.parquet")))


def _get(c, sheet, block_idx, header, year=2024):
    """value in sub-table `block_idx` (0=a,1=b,2=c) at the row whose first column of that block equals `year`, column with the header."""
    x = c[c.sheet == sheet]
    hdr = x[x.row == 7].sort_values("col")
    year_cols = [int(r.col) for r in hdr.itertuples() if str(r.value).strip() == "Year"]
    y0 = year_cols[block_idx]
    nxt = year_cols[block_idx + 1] if block_idx + 1 < len(year_cols) else 10 ** 6
    hc = [int(r.col) for r in hdr.itertuples() if y0 < r.col < nxt and str(r.value).strip() == header][0]
    row = [int(r.row) for r in x[x.col == y0].itertuples() if str(r.value).strip().split(".")[0] == str(year)][0]
    return float(x[(x.row == row) & (x.col == hc)].value.iloc[0])


def run():
    ew, sc = _cells(EW_ODS), _cells(SC_ODS)
    out = []

    def check(name, got, want, tol=0.06):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    g = lambda sh, b, h, c=ew: _get(c, sh, b, h)
    t = _facts("For the report's 2024 gas sample in England and Wales, what would you call the typical use: what are the mean and median, and how much higher is the mean as a percentage of the median?")
    mean, med = g("Table_5", 1, "All dwellings"), g("Table_5", 2, "All dwellings")
    check("mean", _num(t, r"mean ([\d,\.]+) kWh, median"), mean)
    check("median", _num(t, r", median ([\d,\.]+) kWh \(2024"), med)
    check("mean over median %", _num(t, r"is ([\d\.]+) % higher"), (mean / med - 1) * 100, 0.006)
    t = _facts("How much more gas did the detached-house group use on average than purpose-built flats in the 2024 England-and-Wales sample? Give me the difference in kWh and detached divided by flat as a ratio.")
    d, p = g("Table_5", 1, "Detached"), g("Table_5", 1, "Purpose built flat")
    check("difference", _num(t, r"difference ([\d,\.]+) kWh"), d - p)
    check("ratio", _num(t, r"flat = (\d+\.\d+)"), d / p, 0.006)
    t = _facts("Roughly how much gas consumption in TWh is represented by the matched 2024 sample? Use its dwelling count and mean.")
    n = g("Table_5", 0, "All dwellings")
    check("TWh", _num(t, r"about ([\d\.]+) TWh"), n * mean / 1e9, 0.006)
    t = _facts("For a hypothetical retrofit estimate, take 80 detached homes and 120 purpose-built flats, each using its published 2024 England-and-Wales gas-group mean. If use fell by 12%, what would we save in MWh and at £0.07 per kWh?")
    sav = 0.12 * (80 * d + 120 * p)
    check("saving MWh", _num(t, r"saves [\d,\.]+ kWh = ([\d,\.]+) MWh"), sav / 1000, 0.06)
    check("saving GBP", _num(t, r"worth GBP ([\d,\.]+)"), sav * 0.07, 0.006)
    t = _facts("The electricity sample is bigger than the gas sample. By how many dwellings in 2024? Would that difference tell us how many homes have no gas?")
    check("sample difference", _num(t, r"by ([\d,]+) dwellings"), g("Table_6", 0, "All dwellings") - n, 0)
    t = _facts("For detached homes, how do the 2024 gas-sample means compare between Scotland and England and Wales? I need both figures and Scotland's percentage difference against England and Wales.")
    s = g("Table_3", 1, "Detached", sc)
    check("Scotland detached", _num(t, r"Scotland ([\d,\.]+) kWh;"), s)
    check("Scotland pct", _num(t, r"is ([\d\.]+) % relative"), (s / d - 1) * 100, 0.006)
    t = _facts("My sample total looks too large after adding all the property-type columns. What is the actual 2024 gas-sample total, and how do the 'All houses' and 'All flats' subtotals fit into it?")
    check("All dwellings", _num(t, r"figure, ([\d,]+) dwellings"), n, 0)
    check("All houses + flats", _num(t, r"= ([\d,]+)\);"), g("Table_5", 0, "All houses") + g("Table_5", 0, "All flats"), 0)
    t = _facts("I need one mean gas-use figure for the homes up to 100 m² in the 2024 sample. Can you combine the two lower size bands using their dwelling counts, and give me the resulting mean and how many homes it represents?")
    a, b = g("Table_1", 0, "50 or less"), g("Table_1", 0, "51 - 100")
    ma, mb = g("Table_1", 1, "50 or less"), g("Table_1", 1, "51 - 100")
    check("combined mean", _num(t, r"= ([\d,\.]+) kWh mean"), (a * ma + b * mb) / (a + b))
    check("combined homes", _num(t, r"representing ([\d,]+) dwellings"), a + b, 0)
    t = _facts("Could I get the exact median for detached houses and purpose-built flats together by weighting the two published medians by their dwelling counts? Or do we need something more?")
    check("detached median", _num(t, r"Detached ([\d,\.]+) kWh \("), g("Table_5", 2, "Detached"))
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
