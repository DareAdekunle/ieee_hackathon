"""Independent checks of `qaloop.toulousephase` (evaluation only; never used to train or tune a model).

The facts come from the CSV export; the checks recompute from the JSON export of the same six observations (plain `json`).

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_toulousephase
"""
from __future__ import annotations

import json
import re
import sys
import types

from citytools.core import src_path

PACK = "urban_greenery__toulouse-trees-plan"


def _facts(question):
    from qaloop import toulousephase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return toulousephase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    J = {int(r["annee"]): r for r in json.load(open(src_path("SRC_850384cadaf3"), encoding="utf-8"))}
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    t = _facts("Start with the published 2025 cumulative net figure, then add 12,000 plantings and 350 removals. What would the new net total be, and would it pass a 125,000 benchmark?")
    check("hypothetical total", _num(t, r"350 removals = ([\d,]+) trees"), J[2025]["solde_net_cumule"] + 12000 - 350, 0)
    t = _facts("Across the six published entries from 2020 to 2025, what are the total plantings, total removals and net addition?")
    check("total plantings", _num(t, r"total plantings \(gross\) 2020-2025: ([\d,]+)"), sum(r["plantes_annuel"] for r in J.values()), 0)
    check("total removals", _num(t, r"Total removals 2020-2025: ([\d,]+) \("), -sum(r["abattus_annuel"] for r in J.values()), 0)
    check("net addition", _num(t, r"plantings - removals = [\d,]+ - [\d,]+ = ([\d,]+)"), sum(r["plantes_annuel"] + r["abattus_annuel"] for r in J.values()), 0)
    t = _facts("How much did the published cumulative net total go up between the 2023 and 2025 entries? Could you reconcile that with the two intervening annual entries?")
    check("2023->2025", _num(t, r"rose by ([\d,]+) trees"), J[2025]["solde_net_cumule"] - J[2023]["solde_net_cumule"], 0)
    check("annual sum", _num(t, r"2024 [\d,]+ \+ 2025 [\d,]+ = ([\d,]+)"), J[2024]["solde_net_annuel"] + J[2025]["solde_net_annuel"], 0)
    t = _facts("Using 100,000 net additional trees as our comparison benchmark, where does the published 2025 cumulative entry stand? Give the percentage and the number of trees above or below it.")
    check("percent of benchmark", _num(t, r"is ([\d\.]+) % of the 100,000"), J[2025]["solde_net_cumule"] / 1000)
    check("trees above", _num(t, r"i\.e\. ([\d,]+) trees above"), J[2025]["solde_net_cumule"] - 100000, 0)
    t = _facts("Quick check on the 2024 tree figures: the removals are negative in the table. How many were planted, how many were removed, and what was the net addition?")
    check("2024 planted", _num(t, r"planted ([\d,]+);"), J[2024]["plantes_annuel"], 0)
    check("2024 removed", _num(t, r"removed ([\d,]+) \("), -J[2024]["abattus_annuel"], 0)
    check("2024 net", _num(t, r"net addition ([\d,]+) \("), J[2024]["solde_net_annuel"], 0)
    t = _facts("Someone has added every cumulative column entry to get the programme's net gain since 2020. What single published figure should we use instead, and why?")
    check("sum of cumulative entries", _num(t, r"all entries \(sum ([\d,]+)\)"), sum(r["solde_net_cumule"] for r in J.values()), 0)
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
