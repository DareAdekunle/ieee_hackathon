"""Independent checks of `qaloop.sncfphase` (evaluation only; never used to train or tune a model).

The XML editions are scanned with regular expressions on the raw text (no XML parser, no qaloop code); CSVs with the `csv` module.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_sncfphase
"""
from __future__ import annotations

import csv
import re
import sys
import types

from citytools.core import src_path

PACK = "transport__fr-sncf-station-accessibility-connected"


def _facts(question):
    from qaloop import sncfphase
    q = types.SimpleNamespace(Question=question, Context="", pack_id=PACK)
    return sncfphase.block(q, types.SimpleNamespace(pack_id=PACK))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def _text(sid):
    return open(src_path(sid), encoding="utf-8").read()


def run():
    out = []

    def check(name, got, want, tol=0):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    new, old = _text("SRC_ab3be2a176cc"), _text("SRC_6afa987dea8c")
    eq_ids = lambda t: set(re.findall(r'<(?:Lift|Escalator|Travelator)Equipment id="([^"]+)"', t))
    a, b = eq_ids(new), eq_ids(old)
    t = _facts("The equipment total grew between the two editions. How many equipment IDs were added, how many disappeared, and what is the net change?")
    check("added", _num(t, r": (\d+) equipment IDs added"), len(a - b))
    check("removed", _num(t, r", (\d+) disappeared"), len(b - a))
    check("net", _num(t, r"net change ([+-]\d+)"), len(a) - len(b))
    guids = {m.group(1) for m in re.finditer(r'<StopPlace id="[A-Z]{2}:[^:]*:[^:]*:([0-9a-f-]{36}):', new)}
    with open(src_path("SRC_300616157ffd"), newline="", encoding="utf-8-sig") as fh:
        cg = {r["Id_Gare"] for r in csv.DictReader(fh, delimiter=";")}
    t = _facts("Can we call the passenger-station CSV a complete one-to-one copy of the newer XML's StopPlaces? Match by station GUID and report how many are shared and how many occur on only one side.")
    check("XML StopPlaces", _num(t, r"XML \(edition 20261102\) ([\d,]+) StopPlaces"), len(guids))
    check("shared", _num(t, r"shared ([\d,]+);"), len(cg & guids))
    check("CSV only", _num(t, r"only in the CSV ([\d,]+);"), len(cg - guids))
    check("XML only", _num(t, r"only in the XML ([\d,]+)\."), len(guids - cg))
    with open(src_path("SRC_5195dc68e716"), newline="", encoding="utf-8-sig") as fh:
        er = list(csv.DictReader(fh, delimiter=";"))
    t = _facts("Magenta's ASC.PMR 1013 ASA5 is marked active in the XML. Is that enough to recommend it as a working lift in our frozen snapshot?")
    state = [r["Etat de fonctionnement"] for r in er if r["Nom de l'équipement"] == "ASC.PMR 1013 ASA5"][0]
    check("1013 ASA5 state", float(f"operating state {state} " in t), 1.0)
    with open(src_path("SRC_fe5a1ab1b0b3"), newline="", encoding="utf-8-sig") as fh:
        hr = list(csv.reader(fh, delimiter=";"))
    row = [r for r in hr if r[1].startswith("Massiac") and r[2] == "Samedi"][0]
    mins = lambda iv: (int(iv[6:8]) * 60 + int(iv[9:11])) - (int(iv[0:2]) * 60 + int(iv[3:5]))
    t = _facts("Massiac - Blesle closes later on a listed holiday Saturday. Does that mean it is open longer? Compare the two Saturday interval lengths and give the difference.")
    check("Massiac normal minutes", _num(t, r"= \d+ h \d+ min \((\d+) min\); holiday Saturday"), mins(row[3]))
    check("Massiac holiday minutes", _num(t, r"holiday Saturday [\d:-]+ = \d+ h \d+ min \((\d+) min\); difference"), mins(row[4]))
    check("Massiac difference", _num(t, r"difference \d+ h \d+ min \((\d+) min\), the holiday"), mins(row[3]) - mins(row[4]))
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
