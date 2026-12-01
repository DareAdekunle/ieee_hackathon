"""Independent checks of `qaloop.loadphase` (evaluation only; never used to train or tune a model).

The raw CSV is read with the `csv` module and plain Python loops (decimal commas converted by hand) - no pandas, no qaloop code.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_loadphase
"""
from __future__ import annotations

import csv
import itertools
import re
import sys
import types

from citytools.core import find_source, src_path

PACK = "buildings_energy__uci-trindade-portuguese-loads2011-2014"


def _facts(question: str) -> str:
    from qaloop import loadphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return loadphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:600]}")
    return float(m.group(1).replace(",", ""))


def run():
    path = src_path(find_source(PACK, r"EightClients_CompletePeriod\.csv"))
    with open(path, newline="", encoding="utf-8") as fh:
        sample = fh.read(2000)
        fh.seek(0)
        rows = list(csv.reader(fh, delimiter=";" if sample.count(";") > sample.count(",") else ","))
    head, body = rows[0], rows[1:]
    col = {n: i for i, n in enumerate(head)}
    val = lambda r, c: float(r[col[c]].replace(",", "."))
    day = lambda date: [r for r in body if r[0][:10] == date]
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    d = day("2012-01-16")
    kwh = sum(val(r, "MT_162") for r in d) / 4
    t = _facts("For MT_162, how much energy is represented by the rows labelled 16 January 2012? I need kWh.")
    check("MT_162 16 Jan kWh", _num(t, r"= ([\d,\.]+) kWh;"), kwh)
    comb = [val(r, "MT_125") + val(r, "MT_162") + val(r, "MT_200") for r in d]
    t = _facts("For 16 January 2012, what is the highest simultaneous reported total for MT_125, MT_162 and MT_200? Compare it with adding the three separate maxima.")
    check("combined peak", _num(t, r"highest simultaneous total ([\d,\.]+) kW"), max(comb))
    check("sum of separate maxima", _num(t, r"separate maxima ([\d,\.]+) kW"), sum(max(val(r, c) for r in d) for c in ("MT_125", "MT_162", "MT_200")))
    t = _facts("Hypothetical calculation: cap the combined reported power of MT_125, MT_162 and MT_200 at 1250 kW at each label on 16 January 2012. How much energy is removed?")
    check("cap 1250 energy removed", _num(t, r"ENERGY REMOVED = [^=]*= ([\d,\.]+) kWh"), sum(max(0.0, x - 1250) for x in comb) / 4)
    t = _facts("For a tariff exercise, use MT_162 rows labelled 16 January 2012. Charge €0.12/kWh for labels before 07:00 and €0.25/kWh for all remaining labels that date. What is the total?")
    tot = sum(val(r, "MT_162") / 4 * (0.12 if r[0][11:16] < "07:00" else 0.25) for r in d)
    check("tariff total", _num(t, r"TOTAL €([\d,\.]+)"), tot)
    base = {c: sum(val(r, c) for r in d) / 4 for c in ("MT_125", "MT_162", "MT_200")}
    items = [("MT_125", .08 * base["MT_125"], 4000), ("MT_162", .10 * base["MT_162"], 5000), ("MT_200", .06 * base["MT_200"], 6000)]
    best = max((sum(x[1] for x in s) for k in range(4) for s in itertools.combinations(items, k) if sum(x[2] for x in s) <= 9000))
    t = _facts("Hypothetical shortlist: for the 16 January 2012 energy baseline, MT_125 can save 8% at a cost of €4000, MT_162 can save 10% at €5000, and MT_200 can save 6% at €6000. Projects are indivisible, savings add, and the budget is €9000. Which subset maximises the stated kWh saving?")
    check("best shortlist saving", _num(t, r"BEST affordable subset: [\w+, ]+ saving ([\d,\.]+) kWh"), best)
    d = day("2012-03-25")
    zeros = [r for r in d if val(r, "MT_162") == 0]
    t = _facts("For MT_162 on 25 March 2012, how many rows are zero? Are all of them confined to time labels from 01:00 up to but not including 02:00?")
    check("MT_162 25 Mar zero rows", _num(t, r"zero rows (\d+)"), len(zeros), 0)
    check("MT_162 25 Mar mean of all rows", _num(t, r"mean of all \d+ rows ([\d,\.]+) kW"), sum(val(r, "MT_162") for r in d) / len(d))
    t = _facts("How many rows carry a 2012 timestamp? Is the larger count than a 365-day year evidence of duplicate readings?")
    check("2012 rows", _num(t, r"starts with 2012: ([\d,]+)"), sum(1 for r in body if r[0][:4] == "2012"), 0)
    first_pos = next(r[0] for r in body if val(r, "MT_370") > 0)
    t = _facts("MT_370 is all zero in 2011 and 2012. When is its first positive value?")
    out.append(("MT_370 first positive label", first_pos in t, f"expected {first_pos!r} in block"))
    last_pos = [r[0] for r in body if val(r, "MT_347") > 0][-1]
    t = _facts("The MT_347 trace ends with zeros. What is its last positive timestamp?")
    out.append(("MT_347 last positive label", last_pos in t, f"expected {last_pos!r} in block"))
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
