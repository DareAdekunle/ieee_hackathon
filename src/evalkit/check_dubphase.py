"""Independent checks of `qaloop.dubphase` (evaluation only; never used to train or tune a model).

The raw JSON files are loaded into pandas DataFrames and every statistic is recomputed with vectorised pandas operations
(`qaloop.dubphase` itself uses plain Python loops over the records).

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_dubphase
"""
from __future__ import annotations

import itertools
import re
import sys
import types

import pandas as pd

from citytools.core import find_source, src_path

PACK_DCC = None
PACK_DLR = None
PACK = None
POOR = "Poor (Low Vitality/Extensive Defects)"


def _pack_with(*patterns: str) -> str:
    """A Dublin sub-pack whose sources include the file matching `pattern` (DCC and DLR sit in different sub-packs)."""
    cat = pd.read_parquet("data/catalog/packs.parquet")
    for p in cat.pack_id:
        if "dublin-tree-inventories" in p:
            try:
                for pattern in patterns:
                    find_source(p, pattern)
                return p
            except LookupError:
                pass
    raise LookupError(patterns)


def _facts(question: str, pack: str | None = None) -> str:
    from qaloop import dubphase
    pack = pack or PACK_DCC
    q = types.SimpleNamespace(Question=question, Context="", pack_id=pack)
    return dubphase.block(q, types.SimpleNamespace(pack_id=pack))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    global PACK_DCC, PACK_DLR
    PACK_DCC, PACK_DLR = _pack_with(r"DCC\.json", r"InspectionCosts\.csv"), _pack_with(r"DLR\.json")
    dcc = pd.read_json(src_path(find_source(PACK_DCC, r"DCC\.json")), dtype=False)
    dlr = pd.read_json(src_path(find_source(PACK_DLR, r"DLR\.json")), dtype=False)
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    t = _facts("Which DCC street label has the most records after our case-and-space normalisation? Give its total and explain why searching only GRIFFITH AVENUE gives a slightly smaller number.")
    vc = dcc.Street.dropna().str.strip().str.upper().value_counts()
    check("top street total", _num(t, r"most records [A-Z ]+ = ([\d,]+)\."), vc.iloc[0], 0)
    check("literal spelling count", _num(t, r"'GRIFFITH AVENUE' ([\d,]+),"), (dcc.Street == "GRIFFITH AVENUE").sum(), 0)
    t = _facts("For our condition summary, give the number marked Poor and its percentage of all DCC rows. Then give the percentage using only rows with a recorded condition.")
    poor = (dcc.Condition == POOR).sum()
    check("poor count", _num(t, r"records = ([\d\.]+) % of all"), poor / len(dcc) * 100)
    check("poor pct of recorded", _num(t, r"\(not null\) = ([\d\.]+) %"), poor / dcc.Condition.notna().sum() * 100)
    t = _facts("Before we quote an inventory total, how many DCC rows are there, how many distinct ID values, and how many ID values occur more than once? How many rows would an ID-only deduplication discard?")
    vcid = dcc.ID.value_counts()
    check("distinct IDs", _num(t, r"distinct ID values ([\d,]+);"), dcc.ID.nunique(), 0)
    check("IDs occurring more than once", _num(t, r"more than once ([\d,]+) "), (vcid > 1).sum(), 0)
    check("rows discarded by ID dedupe", _num(t, r"discards ([\d,]+) rows"), len(dcc) - dcc.ID.nunique(), 0)
    t = _facts("Under the stated Poor-and-tall screening rule, how many DCC records qualify? How many of those have nonblank Street text for planning a follow-up?")
    pt = dcc[(dcc.Condition == POOR) & dcc.Height.isin(["15 to 20m", "20 to 25m", "Over 25m"]) & (dcc.Species != "Suitable Planting Location")]
    check("poor-and-tall", _num(t, r"Species not 'Suitable Planting Location'\): ([\d,]+) DCC records"), len(pt), 0)
    check("poor-and-tall with street", _num(t, r"with non-null Street ([\d,]+)"), pt.Street.notna().sum(), 0)
    t = _facts("Using the hypothetical inspection costs, which two named streets should we choose to cover the most Poor-and-tall screening records within 550 credits? Give the pair, total cost and covered record count.")
    cost = pd.read_csv(src_path(find_source(PACK_DCC, r"InspectionCosts\.csv"))).set_index("street").hypothetical_cost_credits.to_dict()
    cnt = pt.Street.str.strip().str.lower().value_counts().to_dict()
    best = max(((cnt.get(a, 0) + cnt.get(b, 0), a, b) for a, b in itertools.combinations(cost, 2) if cost[a] + cost[b] <= 550))
    check("best pair coverage", _num(t, r"covering ([\d,]+) records"), best[0], 0)
    t = _facts("For the group whose Species text starts with Acer followed by a space, give the record count, how many are Poor, and the Poor percentage within that group.")
    g = dcc[dcc.Species.fillna("").str.startswith("Acer ")]
    check("Acer count", _num(t, r"starting with 'Acer ': ([\d,]+) records"), len(g), 0)
    check("Acer Poor %", _num(t, r"within the group = ([\d\.]+) %"), (g.Condition == POOR).mean() * 100)
    t = _facts("For Foxrock-Carrickmines, compare the raw Act_height mean with the mean after keeping strictly positive values. Give both means and the number removed.", PACK_DLR)
    fx = dlr[dlr.Location.str.strip() == "Foxrock-Carrickmines"].Act_height.astype(float)
    check("Foxrock raw mean", _num(t, r"zeros included\) = ([\d\.]+);"), fx.mean())
    check("Foxrock positive mean", _num(t, r"records, mean ([\d\.]+);"), fx[fx > 0].mean())
    check("Foxrock removed", _num(t, r"filter (\d+)\."), (fx <= 0).sum(), 0)
    t = _facts("Among DLR rows with blank Location text, are there any that still have a nonblank Site_name, or are both fields always missing together? Give the two counts.", PACK_DLR)
    bl = dlr[dlr.Location.str.strip() == ""]
    check("blank Location & nonblank Site_name", _num(t, r"Site_name non-blank on ([\d,]+) and"), (bl.Site_name.str.strip() != "").sum(), 0)
    check("blank Location & blank Site_name", _num(t, r"also blank on ([\d,]+)\."), (bl.Site_name.str.strip() == "").sum(), 0)
    t = _facts("For the stated screening exercise, remove exactly Stump, Vacant tree pit and Unknown - Dead from Common_nam. Give the count in each excluded group and the records left.", PACK_DLR)
    ex = dlr.Common_nam.isin(["Stump", "Vacant tree pit", "Unknown - Dead"])
    check("exclusion total", _num(t, r"total excluded ([\d,]+);"), ex.sum(), 0)
    check("records left", _num(t, r"records left ([\d,]+) of"), (~ex).sum(), 0)
    t = _facts("Is it possible for a DLR record not labelled Stump to have Act_height=0? How many zero-valued records are there altogether, and how many are not Stump?", PACK_DLR)
    z = dlr[dlr.Act_height.astype(float) == 0]
    check("zero records", _num(t, r"Act_height = 0: ([\d,]+);"), len(z), 0)
    check("zero not Stump", _num(t, r"Stump'\): ([\d,]+) \("), (z.Common_nam != "Stump").sum(), 0)
    t = _facts("The maximum Act_height looks odd. What is the stored maximum and which Tree_code records attain it? Would we be justified in silently changing it to 8.9?", PACK_DLR)
    mx = dlr.Act_height.astype(float).max()
    check("max Act_height", _num(t, r"maximum stored Act_height = ([\d\.]+)"), mx)
    out.append(("max Act_height Tree_codes", all(str(c) in t for c in dlr[dlr.Act_height.astype(float) == mx].Tree_code), "tree codes listed"))
    return out


if __name__ == "__main__":
    res = run()
    for name, ok, detail in res:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)
