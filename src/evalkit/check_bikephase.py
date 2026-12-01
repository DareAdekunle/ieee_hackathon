"""Independent checks of `qaloop.bikephase` (evaluation only; never used to train or tune a model).

The raw day.csv / hour.csv are read with the `csv` module and plain loops: no pandas, no qaloop code.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_bikephase
"""
from __future__ import annotations

import csv
import re
import sys
import types
from collections import defaultdict

from citytools.core import find_source, src_path

PACK = "transport__uci-fanaee-capital-bikeshare2011-2012"


def _facts(question: str) -> str:
    from qaloop import bikephase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return bikephase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:600]}")
    return float(m.group(1).replace(",", ""))


def _read(name):
    with open(src_path(find_source(PACK, name)), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run():
    day, hour = _read(r"day\.csv"), _read(r"hour\.csv")
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    t = _facts("How much did recorded annual rentals grow from 2011 to 2012? I need both annual totals and the percentage change using 2011 as the baseline.")
    y = defaultdict(int)
    for r in day:
        y[r["yr"]] += int(r["cnt"])
    check("2011 total", _num(t, r"2011 = ([\d,]+) rentals, 2012"), y["0"], 0)
    check("2012 total", _num(t, r"2012 = ([\d,]+) rentals, change"), y["1"], 0)
    check("growth %", _num(t, r"= ([\d,\.]+) % of the 2011 total"), (y["1"] - y["0"]) / y["0"] * 100)
    t = _facts("Did the hourly export drop leap day altogether? Check 29 February 2012 and tell me how many hourly rows it has and which hour label is absent.")
    hrs = sorted(int(r["hr"]) for r in hour if r["dteday"] == "2012-02-29")
    check("29 Feb 2012 rows", _num(t, r"2012-02-29: hour.csv has (\d+) hourly rows"), len(hrs), 0)
    miss = sorted(set(range(24)) - set(hrs))
    out.append(("29 Feb 2012 absent label", f"absent hour labels: {', '.join(map(str, miss))}" in t, f"expected absent {miss}"))
    t = _facts("It says there are no missing values. Does that also mean every date has all 24 hour labels? Count the absent date–hour pairs and affected dates, and check for blank hourly cells.")
    per = defaultdict(set)
    for r in hour:
        per[r["dteday"]].add(int(r["hr"]))
    check("absent date-hour pairs", _num(t, r"has [\d,]+ rows: ([\d,]+) date-hour pairs are absent"), len(per) * 24 - len(hour), 0)
    check("affected dates", _num(t, r"spread over (\d+) dates"), sum(1 for s in per.values() if len(s) < 24), 0)
    t = _facts("Does weather category 4 mean there were no rentals? Check all recorded hourly examples, give their number and mean cnt.")
    w = [int(r["cnt"]) for r in hour if r["weathersit"] == "4"]
    check("weathersit 4 count", _num(t, r"weathersit = 4: (\d+)"), len(w), 0)
    check("weathersit 4 mean cnt", _num(t, r"mean cnt ([\d,\.]+);"), sum(w) / len(w))
    t = _facts("Which hour label has the highest mean cnt on working days, and which on other days? Average only recorded hourly rows and give each winning mean.")
    for wd, lab in (("1", "working days"), ("0", "other days")):
        g = defaultdict(list)
        for r in hour:
            if r["workingday"] == wd:
                g[int(r["hr"])].append(int(r["cnt"]))
        best = max(g, key=lambda k: sum(g[k]) / len(g[k]))
        m = re.search(rf"on {lab} \(recorded hourly rows only\): highest hour (\d+) with mean ([\d,\.]+)", t)
        out.append((f"best hour {lab}", bool(m) and int(m.group(1)) == best and abs(float(m.group(2).replace(',', '')) - sum(g[best]) / len(g[best])) < 0.006, f"expected hour {best}"))
    t = _facts("For 2 January 2011, which hour label is absent? Compare the mean normalised temp over recorded hours with a mean that inserts zero for the absent hour and divides by 24. Give both to six decimals.")
    h = [float(r["temp"]) for r in hour if r["dteday"] == "2011-01-02"]
    check("2 Jan 2011 mean temp (recorded)", _num(t, r"over the \d+ recorded hours = ([\d\.]+);"), sum(h) / len(h), 1e-6)
    check("2 Jan 2011 mean temp (zero filled /24)", _num(t, r"divided by 24 = ([\d\.]+);"), sum(h) / 24, 1e-6)
    t = _facts("Try a hypothetical support budget for 29–30 October 2012: 0.50 credits per casual rental, 0.20 per registered rental, plus 15 credits for each of those dates with at least one recorded rental. What is the total?")
    sub = [r for r in hour if r["dteday"] in ("2012-10-29", "2012-10-30")]
    tot = sum(int(r["casual"]) for r in sub) * .5 + sum(int(r["registered"]) for r in sub) * .2 + 15 * len({r["dteday"] for r in sub if int(r["cnt"]) > 0})
    check("support budget total (hour.csv)", _num(t, r"from hour\.csv: .*TOTAL ([\d,\.]+) credits"), tot)
    t = _facts("At hour 17 on working days, should the mean use the number of recorded rows or every working date? Give both denominators and both resulting averages.")
    rows = [int(r["cnt"]) for r in hour if r["hr"] == "17" and r["workingday"] == "1"]
    nwd = sum(1 for r in day if r["workingday"] == "1")
    check("hour 17 mean over rows", _num(t, r"recorded rows \(denominator \d+ rows\) = [\d,]+ / [\d,]+ = ([\d,\.]+) rentals"), sum(rows) / len(rows))
    check("hour 17 mean over working dates", _num(t, r"counted as zero\) = [\d,]+ / [\d,]+ = ([\d,\.]+) rentals"), sum(rows) / nwd)
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
