"""Independent checks of `qaloop.dccphase` (evaluation only; never used to train or tune a model).

CSV/GeoJSON are read with `csv`/`json`; every figure is recomputed with plain loops and Decimal rounding.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_dccphase
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import sys
import types

from citytools.core import find_source, src_path

LEG = "buildings_energy__dcc-civic-offices-legacy-energy"
CERT = "buildings_energy__dcc-display-energy-certificates"


def _csv(pack, pat):
    with open(src_path(find_source(pack, pat)), newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def _facts(question, pack):
    from qaloop import dccphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=pack)
    return dccphase.block(q, types.SimpleNamespace(pack_id=pack))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    rows = _csv(LEG, r"historic-monthly\.csv")
    hdr = rows[0]
    col = {y: hdr.index(y) for y in ("2008", "2009", "2010", "2011")}
    mon = rows[1:13]
    v = lambda y, i: (int(mon[i][col[y]]) if mon[i][col[y]] else None)
    t = _facts("Does this particular CSV nevertheless contain a full 2008 column? Give the populated-month count and its total.", LEG)
    check("2008 sum", _num(t, r"months sum to ([\d,]+)"), sum(v("2008", i) for i in range(12)), 0)
    t = _facts("Please check its 2010 total by adding the months. What is the recomputed total, and does it agree with the Totals row?", LEG)
    check("2010 sum", _num(t, r"gives ([\d,]+);"), sum(v("2010", i) for i in range(12)), 0)
    t = _facts("Did the highest monthly entry stay in the same month from 2009 to 2010? Name each peak month and its value.", LEG)
    check("2009 peak", _num(t, r"2009 peak \w+ = ([\d,]+)"), max(v("2009", i) for i in range(12)), 0)
    check("2010 peak", _num(t, r"2010 peak \w+ = ([\d,]+)"), max(v("2010", i) for i in range(12)), 0)
    t = _facts("The 2011 column looks much lower. How many months are populated, which months are blank, and can we report its sum as a full-year reduction against 2010?", LEG)
    p11 = [v("2011", i) for i in range(12) if v("2011", i) is not None]
    check("2011 populated", _num(t, r"has (\d+) populated"), len(p11), 0)
    check("2011 sum", _num(t, r"sum ([\d,]+)\)"), sum(p11), 0)
    t = _facts("All right, compare January through April in 2010 and 2011 instead. Give the two subtotals and the percentage change relative to 2010.", LEG)
    a, b = sum(v("2010", i) for i in range(4)), sum(v("2011", i) for i in range(4))
    check("Jan-Apr 2010", _num(t, r"2010 subtotal ([\d,]+)"), a, 0)
    check("Jan-Apr 2011", _num(t, r"2011 subtotal ([\d,]+)"), b, 0)
    check("Jan-Apr pct", _num(t, r"= (-?[\d\.]+) %"), (b - a) / a * 100)

    def cert(y):
        r = _csv(CERT, rf"certificates-{y}\.csv")
        h = r[0]
        return [dict(zip(h, x)) for x in r[1:]]
    C22, C23, C25 = cert("2022"), cert("2023"), cert("2025")
    names = [set(x["Building"] for x in c) for c in (C22, C23, C25)]
    common = names[0] & names[1] & names[2]
    t = _facts("How many buildings are listed in each year, how many appear in all three, and can we call the extra entries newly built council properties?", CERT)
    check("buildings 2025", _num(t, r"2025 (\d+);"), len(C25), 0)
    check("common", _num(t, r"snapshots \(exact name\): (\d+)"), len(common), 0)
    f = lambda r, k: float(r[k])
    proxy = lambda r: f(r, "Total m²") * (f(r, "Heating kWh/m²/yr") + f(r, "Electricity kWh/m²/yr"))
    t = _facts("For the briefing, has energy use gone up since the 2023 file? Compare the annualised heating-plus-electricity proxy using every listed row, then using only buildings present in all three files.", CERT)
    a23, a25 = sum(proxy(r) for r in C23), sum(proxy(r) for r in C25)
    c23, c25 = sum(proxy(r) for r in C23 if r["Building"] in common), sum(proxy(r) for r in C25 if r["Building"] in common)
    check("all rows pct", _num(t, r"change \+?(-?[\d\.]+) %\.\n"), (a25 / a23 - 1) * 100)
    check("common pct", _num(t, r"cohort of 22 buildings: .*? change \+?(-?[\d\.]+) %"), (c25 / c23 - 1) * 100)
    t = _facts("For 2023 and 2025, calculate the simple building average and the floor-area-weighted average of electricity intensity for the common buildings. Do they tell the same story?", CERT)
    for y, c in (("2023", C23), ("2025", C25)):
        s = [r for r in c if r["Building"] in common]
        simple = sum(f(r, "Electricity kWh/m²/yr") for r in s) / len(s)
        w = sum(f(r, "Total m²") * f(r, "Electricity kWh/m²/yr") for r in s) / sum(f(r, "Total m²") for r in s)
        check(f"{y} simple", _num(t, rf"{y}: simple mean electricity intensity ([\d\.]+)"), simple)
        check(f"{y} weighted", _num(t, rf"{y}: simple mean electricity intensity [\d\.]+ kWh/m2/yr; floor-area-weighted mean ([\d\.]+)"), w)
    t = _facts("Suppose every listed building could cut electricity use by the same 10%. Which 2025 building offers the largest annualised reduction, and what is that reduction?", CERT)
    best = max(C25, key=lambda r: 0.10 * f(r, "Total m²") * f(r, "Electricity kWh/m²/yr"))
    check("10% cut", _num(t, r"= ([\d,\.]+) kWh/yr \(0\.10"), 0.10 * f(best, "Total m²") * f(best, "Electricity kWh/m²/yr"))
    hi = max(C25, key=lambda r: f(r, "Electricity kWh/m²/yr"))
    check("highest intensity", _num(t, r"at ([\d\.]+) kWh/m2/yr\."), f(hi, "Electricity kWh/m²/yr"))
    t = _facts("In the 2025 certificate snapshot, Coolock Swimming Pool tops the heating-intensity column. Between it and Civic Offices, which has the larger annualised heating proxy?", CERT)
    co = [r for r in C25 if r["Building"] == "Coolock Swimming Pool"][0]
    civ = [r for r in C25 if r["Building"] == "Civic Offices"][0]
    check("Coolock heating proxy", _num(t, r"Coolock ([\d,\.]+) kWh/yr"), f(co, "Total m²") * f(co, "Heating kWh/m²/yr"))
    check("Civic heating proxy", _num(t, r"Civic Offices ([\d,\.]+) kWh/yr \("), f(civ, "Total m²") * f(civ, "Heating kWh/m²/yr"))
    t = _facts("Could you put a number on the change at Civic Offices between 2022 and 2025? Use the heating-plus-electricity annualised proxy.", CERT)
    o = [r for r in C22 if r["Building"] == "Civic Offices"][0]
    check("Civic 2022 proxy", _num(t, r"2022 ([\d,\.]+) kWh/yr;"), proxy(o))
    check("Civic 2025 proxy", _num(t, r"2025 ([\d,\.]+) kWh/yr;"), proxy(civ))
    check("Civic pct", _num(t, r"change (-?[\d\.]+) %"), (proxy(civ) / proxy(o) - 1) * 100)
    t = _facts("The 2025 file has 46173 under Valid Until. Using the stated spreadsheet-date convention, what calendar date is that?", CERT)
    d = dt.date(1899, 12, 30) + dt.timedelta(days=46173)
    check("valid until year", _num(t, r"days = (\d{4})-"), d.year, 0)
    check("valid until day", _num(t, r"days = \d{4}-\d{2}-(\d{2})"), d.day, 0)
    t = _facts("What happened at Central Library between 2023 and 2025? Give the two current ratings and the change in electricity intensity.", CERT)
    l23 = [r for r in C23 if r["Building"] == "Central Library"][0]
    l25 = [r for r in C25 if r["Building"] == "Central Library"][0]
    check("Central Library change", _num(t, r"change \+?(-?[\d\.]+) kWh/m2/yr"), f(l25, "Electricity kWh/m²/yr") - f(l23, "Electricity kWh/m²/yr"))
    gj = lambda y: json.load(open(src_path(find_source(CERT + "__3", rf"certificates-{y}\.geojson"))))["features"]
    t = _facts("Can we use the two supplied GeoJSON files to locate the buildings on a map? Check how many features and usable geometries each actually contains.", CERT + "__3")
    check("geojson 2025 features", _num(t, r"GeoJSON 2025: (\d+) features"), len(gj("2025")), 0)
    check("geojson 2025 geometries", _num(t, r"GeoJSON 2025: \d+ features, (\d+) with"), sum(1 for x in gj("2025") if x.get("geometry")), 0)
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
