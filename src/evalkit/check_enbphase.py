"""Independent checks of `qaloop.enbphase` (evaluation only; never used to train or tune a model).

The workbook is read with openpyxl and the CSV with the `csv` module; every statistic is recomputed with plain loops.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_enbphase
"""
from __future__ import annotations

import csv
import re
import sys
import types
from collections import defaultdict

from citytools.core import find_source, src_path

PACK = "buildings_energy__uci-tsanas-xifara-energy-efficiency2012-connected"


def _facts(question: str) -> str:
    from qaloop import enbphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return enbphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:600]}")
    return float(m.group(1).replace(",", ""))


def run():
    import openpyxl
    wb = openpyxl.load_workbook(src_path(find_source(PACK, r"ENB2012_data\.xlsx")), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = [r for r in ws.iter_rows(min_row=2, max_col=10, values_only=True) if r[0] is not None]
    with open(src_path(find_source(PACK, r"data\.csv")), newline="", encoding="utf-8") as fh:
        crows = [[float(x) for x in r[:10]] for r in list(csv.reader(fh))[1:]]
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    W = [(i + 2, *map(float, r)) for i, r in enumerate(rows)]            # (worksheet row, X1..X8, Y1, Y2)
    check("sample rows", len(W), 768, 0)
    t = _facts("Could I sum all 768 Y1 values and label the result as the city's annual heating consumption? What would be wrong with that interpretation?")
    check("sum Y1", _num(t, r"Sum of all 768 Y1 values = ([\d,\.]+);"), sum(r[9] for r in W))
    t = _facts("In how many supplied configurations is the tabulated Y1 larger than Y2, and what percentage of the sample table is that?")
    n = sum(1 for r in W if r[9] > r[10])
    check("Y1 > Y2 count", _num(t, r"Y1 > Y2: (\d+) of"), n, 0)
    check("Y1 > Y2 pct", _num(t, r"= ([\d\.]+) %"), n / len(W) * 100)
    t = _facts("For X1 = 0.74, X6 = 2 and X7 = 0.40, which X8 setting gives the smallest Y2, and what is that response? Include ties if present.")
    sel = [r for r in W if abs(r[1] - .74) < 1e-9 and r[6] == 2 and abs(r[7] - .4) < 1e-9]
    best = min(sel, key=lambda r: r[10])
    check("min Y2 value", _num(t, r"Y2: smallest ([\d\.]+) at"), best[10])
    out.append(("min Y2 X8 setting", f"X8={int(best[8])} (row {best[0]})" in t, f"expected X8={int(best[8])} row {best[0]}"))
    t = _facts("Shortlist only worksheet rows 26 and 28. For a hypothetical score αY1 + (1 − α)Y2, at what α do they tie? Which row is preferred on each side?")
    a, b = W[24], W[26]
    check("alpha tie", _num(t, r"ties at alpha = ([\d\.]+)"), (b[10] - a[10]) / ((a[9] - a[10]) - (b[9] - b[10])), 1e-6)
    t = _facts("Which workbook configurations are Pareto-optimal when minimising both Y1 and Y2? A row is dominated if another has no higher value on both responses and a lower value on at least one.")
    pareto = [r[0] for r in W if not any(o[9] <= r[9] and o[10] <= r[10] and (o[9] < r[9] or o[10] < r[10]) for o in W)]
    check("pareto rows", _num(t, r": (\d+) rows:"), len(pareto), 0)
    out.append(("pareto row numbers", all(f"row {r} (" in t for r in pareto), f"expected rows {pareto}"))
    t = _facts("If I group records by the five geometric features X1 to X5, how many distinct templates do I get, and how many configurations belong to each?")
    g = defaultdict(int)
    for r in W:
        g[r[1:6]] += 1
    check("templates", _num(t, r"Grouping by X1..X5: (\d+) distinct"), len(g), 0)
    t = _facts("Hold every feature except X6 fixed. How many matched groups does that create, and does every group include all four recorded orientations?")
    gg = defaultdict(set)
    for r in W:
        gg[r[1:6] + r[7:9]].add(r[6])
    check("matched groups", _num(t, r"Grouping on every feature except X6: (\d+) groups"), len(gg), 0)
    check("groups with all 4 orientations", _num(t, r"all 4 orientation codes \([\d, ]+\): (\d+) of"), sum(1 for s in gg.values() if len(s) == 4), 0)
    t = _facts("Before treating the CSV as an exact replacement for the workbook, join them by all eight features. How many feature tuples match, and how many Y1 and Y2 cells differ by more than 1e-10?")
    cmap = {tuple(round(x, 10) for x in r[:8]): r for r in crows}
    matched = [(w, cmap[tuple(round(x, 10) for x in w[1:9])]) for w in W if tuple(round(x, 10) for x in w[1:9]) in cmap]
    check("matched tuples", _num(t, r"matched pairs (\d+)"), len(matched), 0)
    check("Y1 cells differing", _num(t, r"\|Y1 workbook - Y1 CSV\| > 1e-10: (\d+)"), sum(1 for w, c in matched if abs(w[9] - c[8]) > 1e-10), 0)
    check("Y2 cells differing", _num(t, r"\|Y2 difference\| > 1e-10: (\d+)"), sum(1 for w, c in matched if abs(w[10] - c[9]) > 1e-10), 0)
    t = _facts("What is mean Y1 for X5 = 3.5 versus X5 = 7? Give the sample count behind each mean so the dashboard does not hide the weighting.")
    for v, lab in ((3.5, "X5 = 3.5"), (7.0, "X5 = 7")):
        s = [r[9] for r in W if abs(r[5] - v) < 1e-9]
        m = re.search(rf"{re.escape(lab)}: (\d+) rows, mean Y1 = ([\d,\.]+)", t)
        out.append((f"mean Y1 {lab}", bool(m) and int(m.group(1)) == len(s) and abs(float(m.group(2).replace(',', '')) - sum(s) / len(s)) < 0.006, f"expected n={len(s)} mean={sum(s) / len(s):.4f}"))
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
