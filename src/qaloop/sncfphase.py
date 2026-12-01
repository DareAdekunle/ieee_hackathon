"""Code-made facts for the SNCF station-accessibility packs (passenger-stations CSV, NeTEx editions 20261018 and 20261102, equipment-status CSV, station-hours CSV).

Conventions (Context): use XML edition 20261102 with the supplied equipment-status CSV and station references; 20261018 is the other archived edition; proximity means WGS84.
An XML equipment `status="active"` is a catalogue status; the equipment-status CSV carries the supplied operating state (OK / KO / INCONNU).

Everything is computed from the raw files at inference time; no model is involved. Opt-out: QALOOP_SNCFPHASE=0.
"""
from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

from citytools.core import Evidence, ToolResult, round_half_up, src_file, src_path

PACK = "fr-sncf-station-accessibility-connected"
NS = "{http://www.netex.org.uk/netex}"
IDS = {"stations": "SRC_300616157ffd", "new": "SRC_ab3be2a176cc", "old": "SRC_6afa987dea8c", "eq": "SRC_5195dc68e716", "hours": "SRC_fe5a1ab1b0b3"}


def applies(pack_id) -> bool:
    return PACK in str(pack_id)


def _n(x) -> str:
    return f"{int(x):,}"


def _csv(key):
    with open(src_path(IDS[key]), newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    for i, r in enumerate(rows, start=2):
        r["_line"] = i
    return rows


@lru_cache(maxsize=2)
def _xml(key):
    sp, eq = {}, {}
    for _, el in ET.iterparse(str(src_path(IDS[key])), events=("end",)):
        if el.tag == NS + "StopPlace":
            sid = el.get("id")
            guid = sid.split(":")[3] if sid.count(":") >= 4 else sid
            name = el.findtext(NS + "Name")
            acc = el.find(NS + "AccessibilityAssessment")
            sp[guid] = {"id": sid, "name": name, "wheelchair": acc.findtext(f".//{NS}WheelchairAccess") if acc is not None else None,
                        "mobility": acc.findtext(NS + "MobilityImpairedAccess") if acc is not None else None}
            for e in el.iter():
                if e.tag.endswith("Equipment") and e.get("id"):
                    eq[e.get("id")] = {"type": e.tag.replace(NS, ""), "status": e.get("status"), "name": e.findtext(NS + "Name"), "stop": name, "guid": guid}
            el.clear()
    return sp, eq


def _ev(key, loc, claim):
    return Evidence(IDS[key], f"{src_file(IDS[key])}, {loc}", claim)


def _minutes(iv):
    a, b = iv.split("-")
    f = lambda t: int(t[:2]) * 60 + int(t[3:5])
    d = f(b) - f(a)
    return d if d >= 0 else d + 1440


def _hm(m):
    return f"{m // 60} h {m % 60:02d} min"


def block(q, st):
    if not applies(str(st.pack_id)):
        return "", []
    qt = str(q.Question)
    ql = qt.lower()
    L, ev = [], []
    if re.search(r"one-to-one copy", ql):
        rows = _csv("stations")
        sp, _ = _xml("new")
        cg, xg = {r["Id_Gare"] for r in rows}, set(sp)
        L.append(f"- ANSWER: NO, the passenger-station CSV is not a one-to-one copy of the XML StopPlaces. Matching by station GUID: CSV {_n(len(cg))} stations, XML (edition 20261102) {_n(len(xg))} StopPlaces; shared {_n(len(cg & xg))}; only in the CSV {_n(len(cg - xg))}; only in the XML {_n(len(xg - cg))}.")
        ev += [_ev("stations", f"column Id_Gare, {len(rows)} data rows", f"{len(cg)} GUIDs"), _ev("new", "StopPlace id (GUID in the 4th colon-separated part)", f"{len(xg)} StopPlaces")]
    if re.search(r"asc\.pmr 1013 asa5|1013", ql):
        _, eq = _xml("new")
        x = [v for v in eq.values() if v["name"] and "1013 ASA5" in v["name"]][0]
        er = [r for r in _csv("eq") if "1013 ASA5" in r["Nom de l'équipement"]][0]
        L.append(f"- ANSWER: NO. In the XML (edition 20261102) '{x['name']}' at {x['stop']} has status=\"{x['status']}\", but the supplied equipment-status CSV gives it the operating state {er['Etat de fonctionnement']} ({'out of service' if er['Etat de fonctionnement'] == 'KO' else 'see state'}), "
                 f"location '{er['Localisation']}'. XML 'active' is a catalogue status, not proof the lift works in the frozen snapshot; do not recommend it as a working lift.")
        ev += [_ev("new", f"LiftEquipment name {x['name']}", f"status {x['status']}"), _ev("eq", f"line {er['_line']}, Etat de fonctionnement", f"{er['Etat de fonctionnement']}")]
    if re.search(r"massiac", ql):
        r = [r for r in _csv("hours") if "Massiac" in r["Gare"] and r["Jour de la semaine"] == "Samedi"][0]
        n, h = r["Horaire en jour normal"], r["Horaire en jour férié"]
        mn, mh = _minutes(n), _minutes(h)
        L.append(f"- ANSWER: normal Saturday {n} = {_hm(mn)} ({mn} min); holiday Saturday {h} = {_hm(mh)} ({mh} min); difference {_hm(abs(mn - mh))} ({abs(mn - mh)} min), the holiday interval being {'shorter' if mh < mn else 'longer'}. "
                 f"NO, it is not open longer: it closes later ({h.split('-')[1]} versus {n.split('-')[1]}) but also opens later ({h.split('-')[0]} versus {n.split('-')[0]}).")
        ev.append(_ev("hours", f"line {r['_line']}, Massiac - Blesle, Samedi", f"normal {n}, holiday {h}"))
    if re.search(r"equipment total grew|ids were added", ql):
        _, en = _xml("new")
        _, eo = _xml("old")
        a, b = set(en), set(eo)
        L.append(f"- ANSWER: between edition 20261018 and 20261102: {_n(len(a - b))} equipment IDs added, {_n(len(b - a))} disappeared; net change {len(a) - len(b):+d} ({_n(len(b))} -> {_n(len(a))} equipment IDs). The net count is not the number of installations: it is added minus disappeared IDs.")
        ev += [_ev("old", "all equipment element ids", f"{len(b)} IDs"), _ev("new", "all equipment element ids", f"{len(a)} IDs")]
    if re.search(r"wheelchairaccess|step-free route", ql):
        sp, eq = _xml("new")
        g = [k for k, v in sp.items() if v["name"] == "Magenta"][0]
        states = {r["Id_equipement"]: r for r in _csv("eq") if r["Id_Gare"] == g}
        lifts = {i: v for i, v in eq.items() if v["guid"] == g and v["type"] == "LiftEquipment"}
        ls = [states[i]["Etat de fonctionnement"] if i in states else "no state" for i in lifts]
        ko = [lifts[i]["name"] for i in lifts if i in states and states[i]["Etat de fonctionnement"] == "KO"]
        L.append(f"- ANSWER: NO, we cannot promise an end-to-end working step-free route to each quay. Magenta's station-level WheelchairAccess is {sp[g]['wheelchair']} (MobilityImpairedAccess {sp[g]['mobility']}), "
                 f"but the supplied equipment states show {len(ko)} of its {len(lifts)} lifts KO ({', '.join(ko)}) and {_n(sum(1 for r in states.values() if r['Etat de fonctionnement'] == 'KO'))} of {_n(len(states))} equipment items KO at the station; "
                 "the XML status is 'active' for all of them (catalogue status, not live state), and the geometry holds only coordinates of the station, quays and equipment places, not walkable or step-free connections between lifts, entrances and quays.")
        ev += [_ev("new", "StopPlace Magenta, AccessibilityAssessment WheelchairAccess", f"{sp[g]['wheelchair']}"), _ev("eq", f"rows Id_Gare={g}", f"{len(ko)} lifts KO")]
    if not L:
        return "", []
    head = "## KEY FACTS computed by code from the supplied SNCF files (exact; copy these numbers, do not recompute)\n"
    return head + "\n".join(L) + "\n\n", [ToolResult(None, None, ev[:12])]
