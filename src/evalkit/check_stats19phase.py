"""Independent checks of `qaloop.stats19phase` (evaluation only; never used to train or tune a model).

The CSVs are read with the `csv` module (no pandas); every figure is recomputed with plain loops, `datetime` and `math.fsum`.

    CITYTOOLS_PROJECT=. PYTHONPATH=src python -m evalkit.check_stats19phase
"""
from __future__ import annotations

import csv
import math
import re
import sys
import types
from datetime import datetime

from citytools.core import find_source, src_path

PACK = "transport__dft-stats19-2025__2"


def _rd(pack, pat):
    with open(src_path(find_source(pack, pat)), newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _facts(question, ctx="", pack=PACK):
    from qaloop import stats19phase
    q = types.SimpleNamespace(Question=question, Context=ctx, pack_id=pack)
    return stats19phase.block(q, types.SimpleNamespace(pack_id=pack))[0]


def _num(txt, pat):
    m = re.search(pat, txt)
    if not m:
        raise AssertionError(f"pattern {pat!r} not in block:\n{txt[:700]}")
    return float(m.group(1).replace(",", ""))


def run():
    C = _rd(PACK, r"collision-2025")
    V = _rd(PACK, r"vehicle-2025")
    K = _rd(PACK, r"casualty-2025")
    H = _rd("transport__dft-stats19-2025", r"historical-revisions-data")
    pf = {r["collision_index"]: r["police_force"] for r in C}
    out = []

    def check(name, got, want, tol=0.006):
        out.append((name, abs(got - want) <= tol, f"qaloop {got} vs independent {want}"))

    # --- Metropolitan bus / coach
    met = {k for k, v in pf.items() if v == "1"}
    bus = [(r["collision_index"], r["vehicle_reference"]) for r in V if r["collision_index"] in met and r["vehicle_type"] == "11"]
    t = _facts("For the Metropolitan Police area, how many 2025 collisions involved a bus or coach, and how many bus/coach vehicle records do those represent? I need the incident count and vehicle count separately.")
    check("bus collisions", _num(t, r"ANSWER: ([\d,]+) Metropolitan"), len({b[0] for b in bus}), 0)
    check("bus vehicles", _num(t, r"hold ([\d,]+) bus/coach"), len(bus), 0)
    bset, bcoll = set(bus), {b[0] for b in bus}
    linked = [r for r in K if (r["collision_index"], r["vehicle_reference"]) in bset]
    t = _facts("Among casualties associated with Metropolitan Police bus/coach vehicle records, how many were passengers? What percentage of that linked casualty group is that?")
    p = sum(1 for r in linked if r["casualty_class"] == "2")
    check("passengers", _num(t, r"ANSWER: ([\d,]+) of"), p, 0)
    check("linked", _num(t, r"of the ([\d,]+) casualties linked"), len(linked), 0)
    check("passenger %", _num(t, r"= ([\d\.]+) %"), 100 * p / len(linked), 0.006)
    t = _facts("Our bus-safety slide says 308 pedestrian casualties. Is that everyone in a collision involving a bus, or everyone linked to the bus vehicle itself? Give both counts and the difference.",
               "Metropolitan Police bus and coach review.")
    pa = sum(1 for r in K if r["collision_index"] in bcoll and r["casualty_class"] == "3")
    pl = sum(1 for r in linked if r["casualty_class"] == "3")
    check("pedestrians collision-level", _num(t, r"ANSWER: ([\d,]+) pedestrian"), pa, 0)
    check("pedestrians linked", _num(t, r"versus ([\d,]+) pedestrians linked"), pl, 0)
    check("pedestrian difference", _num(t, r"Difference (\d+)"), pa - pl, 0)

    # --- e-scooter
    ev = [r for r in V if r["escooter_flag"] == "1" and r["collision_index"] in met]
    ec = [r for r in K if r["escooter_flag"] == "1" and r["collision_index"] in met]
    t = _facts("How many Metropolitan Police vehicle records are explicitly flagged as e-scooters, and how many collisions do those records belong to?")
    check("escooter vehicles", _num(t, r"ANSWER: Metropolitan Police: ([\d,]+) vehicle"), len(ev), 0)
    check("escooter vehicle collisions", _num(t, r"belonging to ([\d,]+) collisions"), len({r["collision_index"] for r in ev}), 0)
    t = _facts("And on the casualty side, how many Metropolitan Police records are explicitly e-scooter-flagged, across how many collisions? Why should that not automatically equal the vehicle-record total?")
    check("escooter casualties", _num(t, r"ANSWER: Casualty side, Metropolitan Police: ([\d,]+) casualty"), len(ec), 0)
    check("escooter casualty collisions", _num(t, r"across ([\d,]+) collisions"), len({r["collision_index"] for r in ec}), 0)
    t = _facts("Someone filtered all GB casualties to casualty_type 23 and called the result an e-scooter total. How many rows did that select, and is the supplied codebook enough to justify that label?")
    check("casualty_type 23", _num(t, r"selected ([\d,]+) casualty rows"), sum(1 for r in K if r["casualty_type"] == "23"), 0)
    check("escooter flag GB", _num(t, r"escooter_flag=1 marks ([\d,]+)"), sum(1 for r in K if r["escooter_flag"] == "1"), 0)

    # --- zero-year-old
    kk = [r for r in K if r["collision_index"] == "2025010606376"][0]
    vv = [r for r in V if r["collision_index"] == "2025010606376" and r["vehicle_reference"] == kk["vehicle_reference"]][0]
    t = _facts("The audit flagged a zero-year-old driver in collision 2025010606376, vehicle 1, casualty 1. Can you check the casualty age, the associated driver age and the casualty's role before we change anything?")
    check("casualty age", _num(t, r"casualty age (-?\d+)"), int(kk["age_of_casualty"]), 0)
    check("driver age", _num(t, r"driver age \(vehicle \d\): (-?\d+)"), int(vv["age_of_driver"]), 0)
    check("casualty class", _num(t, r"casualty_class (\d)"), int(kk["casualty_class"]), 0)

    # --- severity
    for f, nm in (("43", "Thames Valley"), ("44", "Hampshire")):
        ks = [r for r in K if pf[r["collision_index"]] == f]
        rec = sum(1 for r in ks if r["casualty_severity"] == "2")
        fat = sum(1 for r in ks if r["casualty_severity"] == "1")
        adj = math.fsum(float(r["casualty_adjusted_severity_serious"]) for r in ks if r["casualty_severity"] != "1")
        ibs = sum(1 for r in ks if r["casualty_injury_based"] == "1")
        q = f"For {nm}, compare the recorded serious-casualty count with the severity-adjusted serious total. What is the difference?"
        t = _facts(q, "Severity reporting in two police areas.")
        check(f"{nm} recorded", _num(t, r"recorded serious casualties ([\d,]+)"), rec, 0)
        check(f"{nm} adjusted", _num(t, r"adjusted serious total ([\d,\.]+)"), adj, 0.006)
        check(f"{nm} change", _num(t, r"signed change ([+-][\d\.]+)"), adj - rec, 0.006)
        t2 = _facts(f"For the {nm} briefing we want adjusted serious casualties plus recorded fatalities. What total?", "Severity reporting in two police areas.")
        check(f"{nm} adjusted+fatal", _num(t2, r"= ([\d,\.]+)\. Zero"), adj + fat, 0.006)
        t3 = _facts("What share of casualty records used injury-based reporting in Thames Valley and Hampshire? Which has the greater uncertainty?", "Severity reporting in two police areas.")
        check(f"{nm} injury-based %", _num(t3, rf"- {nm}: [\d,]+ of [\d,]+ casualty records used injury-based reporting = ([\d\.]+) %"), 100 * ibs / len(ks), 0.006)

    # --- West Midlands
    wm = [r for r in K if pf[r["collision_index"]] == "20"]
    ages = [int(r["age_of_casualty"]) for r in wm]
    u = [r for r in wm if 0 <= int(r["age_of_casualty"]) <= 15]
    t = _facts("For West Midlands, how many casualties were under 16? Also give the numbers with age missing and age recorded as zero.", "West Midlands child-casualty review.")
    check("WM under 16", _num(t, r"\(age 0-15 inclusive\): ([\d,]+)"), len(u), 0)
    check("WM missing", _num(t, r"Age missing \(-1\): ([\d,]+)"), ages.count(-1), 0)
    check("WM zero", _num(t, r"recorded as zero: ([\d,]+)"), ages.count(0), 0)
    t = _facts("What percentage of West Midlands casualties were under 16? Please show the result both with all casualties as the denominator and with only known ages.", "West Midlands child-casualty review.")
    check("WM % all", _num(t, r"casualties 727: ([\d\.]+) %") if False else _num(t, r": ([\d\.]+) % of all"), 100 * len(u) / len(wm), 0.006)
    check("WM % known", _num(t, r"; ([\d\.]+) % of the"), 100 * len(u) / (len(wm) - ages.count(-1)), 0.006)
    cdt = {r["collision_index"]: (datetime.strptime(r["date"], "%d/%m/%Y"), r["time"]) for r in C}
    def inwin(r):
        d, tm = cdt[r["collision_index"]]
        return d.weekday() < 5 and (("08:00" <= tm < "09:00") or ("15:00" <= tm < "16:00"))
    win = [r for r in u if inwin(r)]
    t = _facts("Using the weekday time windows in the methods note, how many West Midlands under-16 casualties fall in those windows, and how many separate collisions are involved?", "West Midlands child-casualty review.")
    check("WM window casualties", _num(t, r"ANSWER: ([\d,]+) West Midlands"), len(win), 0)
    check("WM window collisions", _num(t, r"in ([\d,]+) separate"), len({r["collision_index"] for r in win}), 0)
    t = _facts("Of that under-16 weekday-window group, how many were pedestrians and what share is that? Is it accurate to describe them all as walking to or from school?", "West Midlands child-casualty review.")
    pw = sum(1 for r in win if r["casualty_class"] == "3")
    check("WM window pedestrians", _num(t, r"windows, ([\d,]+) were pedestrians"), pw, 0)
    check("WM window pedestrian %", _num(t, r"= ([\d\.]+) %"), 100 * pw / len(win), 0.006)

    # --- calendar
    mrows = [r for r in C if r["police_force"] == "1"]
    sun = [r for r in mrows if datetime.strptime(r["date"], "%d/%m/%Y").weekday() == 6 and r["time"] < "02:00"]
    t = _facts("For the Metropolitan Police area, how many collisions are dated Sunday between 00:00 inclusive and 02:00 exclusive? Should I move them into Saturday?")
    check("Sunday 00-02", _num(t, r"ANSWER: ([\d,]+) Metropolitan"), len(sun), 0)
    t = _facts("There are Metropolitan Police collisions on 30March 2025. How many are in the file that day, and can I convert every recorded time to UTC simply by subtracting one hour?")
    check("30 March", _num(t, r"ANSWER: ([\d,]+) Metropolitan"), sum(1 for r in mrows if r["date"] == "30/03/2025"), 0)
    t = _facts("The Metropolitan Police log has dates 03/04/2025 and 04/03/2025. What dates do those mean here, and how many collisions are recorded on each?")
    check("03/04", _num(t, r"3 April 2025 with ([\d,]+)"), sum(1 for r in mrows if r["date"] == "03/04/2025"), 0)
    check("04/03", _num(t, r"4 March 2025 with ([\d,]+)"), sum(1 for r in mrows if r["date"] == "04/03/2025"), 0)
    bad = sum(1 for r in C if (datetime.strptime(r["date"], "%d/%m/%Y").isoweekday() % 7 + 1) != int(r["day_of_week"]))
    t = _facts("Before we use weekday filters, can you check the day_of_week code against the actual calendar date across the GB collision file? How many disagree?")
    check("day_of_week disagreements", _num(t, r"ANSWER: ([\d,]+) of the"), bad, 0)

    # --- revisions
    t = _facts("The historical revisions CSV is quite long. How many change rows and distinct collision IDs does it contain? Should either number be added to the 2025 collision total?", pack="transport__dft-stats19-2025")
    check("revision rows", _num(t, r"has ([\d,]+) change rows"), len(H), 0)
    check("revision distinct IDs", _num(t, r"and ([\d,]+) distinct"), len({r["accident_index"] for r in H}), 0)
    t = _facts("What exactly changed for collision 199850A310813? Give its event year, revision date and the old-to-new values for each changed field.", pack="transport__dft-stats19-2025")
    mine = [r for r in H if r["accident_index"] == "199850A310813"]
    check("changed fields", _num(t, r"(\d+) fields were revised"), len(mine), 0)
    check("event year", _num(t, r"accident_year (\d{4})"), int(mine[0]["accident_year"]), 0)
    return out


if __name__ == "__main__":
    res = run()
    for n, ok, d in res:
        print(("PASS " if ok else "FAIL ") + n + "  " + d)
    bad = [r for r in res if not r[1]]
    print(f"\n{len(res) - len(bad)}/{len(res)} checks pass")
    sys.exit(1 if bad else 0)
