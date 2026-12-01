"""Independent checks of `qaloop.montrealphase` (evaluation only; never used to train or tune a model).

The CSVs are read with the `csv` module (no pandas); every figure is recomputed with plain loops and sets.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_montrealphase
"""
from __future__ import annotations

import csv
import re
import sys
import types

from citytools.core import find_source, src_path

BASE = "urban_greenery__montreal-public-trees-native2026"


def _rd(pack, pat, enc="utf-8"):
    with open(src_path(find_source(pack, pat)), newline="", encoding=enc, errors="replace") as fh:
        return list(csv.DictReader(fh))


def _facts(question, pack=BASE):
    from qaloop import montrealphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=pack)
    return montrealphase.block(q, types.SimpleNamespace(pack_id=pack))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def _f(s):
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def run():
    O = _rd(BASE, r"outremont\.csv", "cp1252")
    N = _rd(BASE + "__2", r"north\.csv")
    C = _rd(BASE + "__3", r"current\.csv")
    H = _rd(BASE + "__7", r"history\.csv")
    out = []

    def check(name, got, want, tol=0):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    check("Outremont rows", _num(_facts("The coverage table says Outremont data are unavailable. Should I tell my colleague that there is no Outremont file in this package?"), r"CSV with ([\d,]+) data"), len(O))
    t = _facts("There are no blank DHP values in Outremont. Can I write that every row therefore has a positive diameter measurement?")
    check("Outremont DHP <= 0", _num(t, r"but ([\d,]+) records have a DHP"), sum(1 for r in O if (_f(r["DHP"]) is not None and _f(r["DHP"]) <= 0)))
    check("Outremont DHP blank", _num(t, r"has ([\d,]+) blank"), sum(1 for r in O if r["DHP"] == ""))
    t = _facts("Could I just count every distinct Essence_Latin label in Montréal-Nord as a biological species? One of the common labels is SANS REMPLACEMENT.", BASE + "__2")
    check("Nord distinct labels", _num(t, r"with ([\d,]+) distinct"), len({r["Essence_Latin"] for r in N}))
    check("Nord SANS REMPLACEMENT", _num(t, r"\('without replacement', ([\d,]+) records"), sum(1 for r in N if r["Essence_Latin"] == "SANS REMPLACEMENT"))
    t = _facts("For Montréal-Nord, how many rows do we have, and how many distinct Arrond/Invent/No_empl combinations? Would row count silently overcount those recorded keys?", BASE + "__2")
    check("Nord rows", _num(t, r"has ([\d,]+) data rows"), len(N))
    keys = {(r["Arrond"], r["Invent"], r["No_empl"]) for r in N}
    check("Nord keys", _num(t, r"and ([\d,]+) distinct"), len(keys))
    t = _facts("I am reviewing missing measurements in Montréal-Nord. How many DHP values are blank, and how many present values are zero or negative?", BASE + "__2")
    check("Nord DHP blank", _num(t, r"DHP: ([\d,]+) blank"), sum(1 for r in N if r["DHP"] == ""))
    check("Nord DHP <= 0", _num(t, r"present values ([\d,]+) are zero"), sum(1 for r in N if (_f(r["DHP"]) is not None and _f(r["DHP"]) <= 0)))
    t = _facts("I need a simple breakdown for the consolidated file: how many rows are street trees and how many are off-street? Include the total.", BASE + "__4")
    check("current R", _num(t, r"street \(R\) ([\d,]+)"), sum(1 for r in C if r["INV_TYPE"] == "R"))
    check("current H", _num(t, r"\(H, hors rue\) ([\d,]+)"), sum(1 for r in C if r["INV_TYPE"] == "H"))
    check("current total", _num(t, r"total ([\d,]+)\."), len(C))
    t = _facts("Our importer puts blank diameters and values at or below zero into the same bucket. How many of each are actually in the consolidated file? Please keep them separate.", BASE + "__3")
    check("current blank", _num(t, r"file: ([\d,]+) blank"), sum(1 for r in C if r["DHP"] == ""))
    check("current <= 0", _num(t, r"and ([\d,]+) records with a DHP"), sum(1 for r in C if (_f(r["DHP"]) is not None and _f(r["DHP"]) <= 0)))
    t = _facts("Does the pair INV_TYPE and EMP_NO identify one row in this consolidated snapshot? I want an actual duplicate check.", BASE + "__3")
    seen, dup = set(), 0
    for r in C:
        k = (r["INV_TYPE"], r["EMP_NO"])
        dup += k in seen
        seen.add(k)
    check("current duplicate pairs", _num(t, r"so ([\d,]+) duplicate"), dup)
    t = _facts("There are more identifier pairs in the history than rows in today's consolidated file. Is subtracting the two a valid estimate of trees removed?", BASE + "__7")
    hp, cp = {(r["RAD_TYPE"], r["RAD_EMP_NO"]) for r in H}, {(r["INV_TYPE"], r["EMP_NO"]) for r in C}
    check("history pairs", _num(t, r"History has ([\d,]+) distinct"), len(hp))
    check("history not current", _num(t, r"but ([\d,]+) history pairs"), len(hp - cp))
    check("current not history", _num(t, r"while ([\d,]+) consolidated pairs"), len(cp - hp))
    t = _facts("The history file has a lot more rows than I expected. How many measurements and distinct RAD_TYPE/RAD_EMP_NO pairs are there?", BASE + "__16")
    check("history rows", _num(t, r"has ([\d,]+) measurement"), len(H))
    t = _facts("How many history measurements have a DHP value at or below zero? Does that tell us how many dead trees there were?", BASE + "__14")
    check("history <= 0", _num(t, r"ANSWER: ([\d,]+) history"), sum(1 for r in H if (_f(r["RAD_DHP"]) is not None and _f(r["RAD_DHP"]) <= 0)))
    t = _facts("My map stays empty when I use Outremont's Latitude/Longitude fields. Are projected coordinates still available? Give the number of rows with complete Latitude/Longitude pairs and with complete Coord_X/Coord_Y pairs.")
    check("Outremont lat/lon pairs", _num(t, r"Latitude/Longitude pair: ([\d,]+)"), sum(1 for r in O if r["Latitude"] and r["Longitude"]))
    check("Outremont X/Y pairs", _num(t, r"Coord_X/Coord_Y pair: ([\d,]+) of"), sum(1 for r in O if r["Coord_X"] and r["Coord_Y"]))
    t = _facts("Can you give me a street-versus-off-street split for Outremont by counting INV_TYPE? The rows have street addresses.")
    check("Outremont INV_TYPE filled", _num(t, r"\(([\d,]+) filled\)"), sum(1 for r in O if r["INV_TYPE"]))
    t = _facts("The old coverage table marks LaSalle and Saint-Laurent as included in the unified file. Are their borough codes actually present in the consolidated CSV we received?", BASE + "__5")
    present = {r["ARROND"] for r in C}
    check("codes 13/27 absent", float("13" not in present and "27" not in present), 1.0)
    check("borough code count", _num(t, r"\(([\d]+) boroughs\)"), len(present))
    t = _facts("For an age estimate, can I use Date_Releve as the planting date when Date_Plantation is blank?", BASE + "__4")
    check("blank Date_Plantation", _num(t, r"blank in ([\d,]+) of"), sum(1 for r in C if r["Date_Plantation"] == ""))
    t = _facts("Can we assign the Montréal-Nord records to their nearest bus stop using just the coordinates supplied in that borough file?", BASE + "__13")
    check("Nord rows with X/Y", _num(t, r"\(([\d,]+) rows with coordinates\)"), sum(1 for r in N if r["X"] and r["Y"]))
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
