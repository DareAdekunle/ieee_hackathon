"""Independent checks of `qaloop.ethphase` (evaluation only; never used to train or tune a model).

Both workbooks are read with openpyxl (stored values); every figure is recomputed with plain Python.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_ethphase
"""
from __future__ import annotations

import re
import sys
import types

from citytools.core import find_source, src_path

PACK = "buildings_energy__za-ethekwini-electricity-services-statistics-connected"


def _facts(question: str) -> str:
    from qaloop import ethphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return ethphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    import openpyxl
    ws = openpyxl.load_workbook(src_path(find_source(PACK, r"electricity-use-ethekwini\.xlsx")), data_only=True).worksheets[0]
    U = {r[0]: r for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
    fb = openpyxl.load_workbook(src_path(find_source(PACK, r"free-basic-electricity-claims\.xlsx")), data_only=True).worksheets[0]
    F = {r[0]: r[1] for r in fb.iter_rows(min_row=2, values_only=True) if r[0]}
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    # columns: 0 label, 1 kVA, 2 kVA growth, 3 sold, 4 sold g, 5 purchased, 6 purch g, 7 loss, 8 pf, 9 lf, 10 customers
    a, b = U["2007/2008"], U["2018/2019"]
    t = _facts("Compare 2007/2008 with 2018/2019. What percentage change is there in customer accounts, and what percentage change in energy sold, using 2007/2008 as the base for each?")
    check("customers change %", _num(t, r"customer accounts [\d,]+ -> [\d,]+ = (-?[\d\.]+) %"), (b[10] - a[10]) / a[10] * 100)
    check("sold change %", _num(t, r"energy sold (-?[\d\.]+) %;"), (b[3] - a[3]) / a[3] * 100)
    t = _facts("Which period has the highest energy sold in this file? Give its value in GWh.")
    k = max(U.values(), key=lambda r: r[3])
    out.append(("highest sold label", k[0] in t, f"expected {k[0]}"))
    check("highest sold GWh", _num(t, r"= ([\d,\.]+) GWh"), k[3] / 1e6)
    t = _facts("When was the largest recorded maximum kVA, and how large was it? Keep the power unit distinct from energy sold.")
    k = max(U.values(), key=lambda r: r[1])
    out.append(("largest kVA label", k[0] in t, f"expected {k[0]}"))
    check("largest kVA value", _num(t, r"with ([\d,\.]+) kVA"), k[1])
    t = _facts("For a hypothetical retrospective screen, keep periods with reported loss strictly above 7% and at least 700,000 customer accounts. Which period labels qualify?")
    hit = [r[0] for r in U.values() if r[7] is not None and r[7] > 0.07 and r[10] >= 700000]
    out.append(("screen labels", all(h in t for h in hit), f"expected {hit}"))
    t = _facts("For 2018/2019, how much purchased energy was not sold? Give the gap in GWh and as a percentage of energy purchased.")
    check("gap GWh", _num(t, r"= ([\d,\.]+) GWh not sold"), (b[5] - b[3]) / 1e6)
    check("gap % of purchased", _num(t, r"not sold = ([\d\.]+) % of purchased"), (b[5] - b[3]) / b[5] * 100)
    t = _facts("For 2014/2015 through 2018/2019 combined, what loss percentage follows from total purchases minus total sales, divided by total purchases? How does it compare with a simple average of the five reported loss percentages?")
    ys = ["2014/2015", "2015/2016", "2016/2017", "2017/2018", "2018/2019"]
    S, P = sum(U[y][3] for y in ys), sum(U[y][5] for y in ys)
    check("combined loss %", _num(t, r"combined loss = \(purchased - sold\) / purchased = ([\d\.]+) %"), (P - S) / P * 100)
    check("simple average loss %", _num(t, r"simple average of the reported loss percentages = ([\d\.]+) %"), sum(U[y][7] for y in ys) / 5 * 100)
    t = _facts("For a hypothetical peak-power estimate in 2018/2019, use P(kW)=S(kVA)×the recorded power factor. What does that formula give?")
    check("P(kW)", _num(t, r"= ([\d,\.]+) kW \("), b[1] * b[8])
    t = _facts("For 2018/2019, what is energy sold per reported customer account? Can we present that number as average household electricity use?")
    check("kWh per account", _num(t, r"accounts = ([\d,\.]+) kWh per account"), b[3] / b[10])
    t = _facts("For 2009/2010, compare the published loss percentage with 100×(purchased−sold)/purchased. What does each give to two decimals?")
    c = U["2009/2010"]
    check("recomputed loss 2009/2010", _num(t, r"\(purchased - sold\) / purchased = ([\d\.]+) %;"), 100 * (c[5] - c[3]) / c[5])
    t = _facts("How did the reported average FBE claims figure change from 16/17 to 17/18? Give the absolute increase and the percentage increase relative to 16/17.")
    check("FBE abs change", _num(t, r"absolute increase ([\d,]+);"), F["17/18"] - F["16/17"], 0)
    check("FBE pct change", _num(t, r"relative to 16/17 = ([\d\.]+) %"), (F["17/18"] - F["16/17"]) / F["16/17"] * 100)
    t = _facts("Match 17/18 in the FBE workbook to 2017/2018 in the utility series. What percentage is the average FBE claims indicator divided by all customer accounts?")
    check("FBE / customers %", _num(t, r"= ([\d\.]+) %\. This is not"), F["17/18"] / U["2017/2018"][10] * 100)
    t = _facts("The 10/11 claims figure has a fractional value. What is it to two decimals?")
    check("10/11 value", _num(t, r"stored [\d\.]+ = ([\d,\.]+);"), F["10/11"])
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
